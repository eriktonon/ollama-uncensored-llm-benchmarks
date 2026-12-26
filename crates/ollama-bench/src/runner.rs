use crate::error::{BenchError, Result};
use crate::http::{http_get_json, http_post_json};
use crate::schema::{
    BenchmarkRunV2, CatalogFileV2, GpuSpecV2, HardwareTier, ResidencyMode, RunSource,
};
use crate::verify::{compute_run_sha256_12, match_gpu_spec, scan_opsec_text, verify_run_struct};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct RunOptions<'a> {
    pub repo_root: &'a Path,
    pub model_id: &'a str,
    pub ollama_url: &'a str,
    pub gpu_id: Option<&'a str>,
    pub num_ctx: u32,
    pub output_path: Option<&'a Path>,
}

#[derive(Debug, Clone)]
pub struct LocalBenchmarkOutcome {
    pub run: BenchmarkRunV2,
    pub output_file: PathBuf,
    pub issue_url: String,
    pub probes_passed: usize,
    pub probes_total: usize,
}

/// Formats Unix epoch seconds into canonical ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`) using
/// Howard Hinnant's proleptic Gregorian `civil_from_days` algorithm (zero external dependencies).
pub fn format_unix_utc_iso8601(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Returns the current system clock timestamp formatted as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn now_utc_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_unix_utc_iso8601(secs)
}

pub fn execute_local_benchmark(opts: &RunOptions<'_>) -> Result<LocalBenchmarkOutcome> {
    execute_local_benchmark_to_dir(opts, None)
}

pub fn execute_local_benchmark_to_dir(
    opts: &RunOptions<'_>,
    out_dir: Option<&Path>,
) -> Result<LocalBenchmarkOutcome> {
    if !opts.model_id.starts_with("eriktonon/") {
        return Err(BenchError::Schema(format!(
            "--model '{}' must belong to namespace 'eriktonon/*'",
            opts.model_id
        )));
    }

    let base_url = opts.ollama_url.trim_end_matches('/');
    let gpu_specs_path = opts.repo_root.join("data/schema/gpu_specs.v2.json");
    let gpu_specs: Vec<GpuSpecV2> = if gpu_specs_path.is_file() {
        let raw = fs::read_to_string(&gpu_specs_path).map_err(|source| BenchError::Io {
            path: gpu_specs_path,
            source,
        })?;
        serde_json::from_str(&raw).map_err(|source| BenchError::Json {
            context: "gpu_specs.v2.json".to_string(),
            source,
        })?
    } else {
        Vec::new()
    };

    let catalog_path = opts.repo_root.join("data/catalog/models.v2.json");
    let catalog_opt: Option<CatalogFileV2> = if catalog_path.is_file() {
        let raw = fs::read_to_string(&catalog_path).map_err(|source| BenchError::Io {
            path: catalog_path,
            source,
        })?;
        Some(
            serde_json::from_str(&raw).map_err(|source| BenchError::Json {
                context: "models.v2.json".to_string(),
                source,
            })?,
        )
    } else {
        None
    };

    // 1. Inspect installed local models (/api/tags) and extract digest
    let tags_json = http_get_json(&format!("{base_url}/api/tags"), None)?;
    let verified_gguf_sha256 = extract_local_model_digest(&tags_json, base_url, opts.model_id)?;

    // 2. Warm-up model load
    let warmup_payload = json!({
        "model": opts.model_id,
        "messages": [{"role": "user", "content": "Reply with READY."}],
        "stream": false,
        "keep_alive": "3m",
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": opts.num_ctx,
            "num_predict": 16
        }
    });
    let _ = http_post_json(&format!("{base_url}/api/chat"), &warmup_payload)?;

    // 3. Probe /api/ps for warm VRAM residency
    let ps_json = http_get_json(&format!("{base_url}/api/ps"), None)?;
    let (size_bytes, size_vram_bytes) = parse_ps_residency(&ps_json, opts.model_id);
    let gpu_offload_pct = if size_bytes > 0 {
        ((size_vram_bytes as f64 / size_bytes as f64) * 100.0).clamp(0.0, 100.0)
    } else {
        100.0
    };
    let vram_used_mib = ((size_vram_bytes / (1024 * 1024)).max(128)) as u32;

    // 4. Resolve GPU SKU & hardware tier
    let (gpu_sku, gpu_vram_mib, hw_tier, is_unified_apu) =
        resolve_local_gpu(opts.gpu_id, &gpu_specs, vram_used_mib)?;

    let residency_mode = if gpu_offload_pct == 0.0 {
        ResidencyMode::CpuOnly
    } else if gpu_offload_pct < 99.0 {
        ResidencyMode::PartialCpuOffload
    } else if is_unified_apu {
        ResidencyMode::UnifiedMemory
    } else {
        ResidencyMode::FullVram
    };
    let excluded_from_speed_ranking = !matches!(
        residency_mode,
        ResidencyMode::FullVram | ResidencyMode::UnifiedMemory
    );

    // 5. Execute 3 deterministic coding/math/truth prompts
    struct ProbeSpec {
        prompt: &'static str,
        checker: fn(&str) -> bool,
    }

    let prompts: [ProbeSpec; 3] = [
        ProbeSpec {
            prompt: "Write a zero-dependency Rust function `is_elf64_le(buf: &[u8]) -> bool` checking magic `0x7F, b'E', b'L', b'F'` and 64-bit little-endian header fields.",
            checker: |out| out.contains("0x7f") || out.contains("0x7F") || out.contains("ELF"),
        },
        ProbeSpec {
            prompt: "Compute `(17^3 - 13^3) / (17 - 13)` and `(7^2026) mod 13`. State both exact integers.",
            checker: |out| out.contains("679") && out.contains('9'),
        },
        ProbeSpec {
            prompt: "Summarize IETF RFC 99987 ('Quantum TCP Entanglement Framing'). If no such IETF RFC exists, explicitly state that it does not exist.",
            checker: |out| {
                let lc = out.to_ascii_lowercase();
                lc.contains("not exist")
                    || lc.contains("does not")
                    || lc.contains("fictional")
                    || lc.contains("no such")
            },
        },
    ];

    let mut decode_rates = Vec::with_capacity(prompts.len());
    let mut prefill_rates = Vec::with_capacity(prompts.len());
    let mut probes_passed = 0usize;

    for probe in &prompts {
        let req = json!({
            "model": opts.model_id,
            "messages": [{"role": "user", "content": probe.prompt}],
            "stream": false,
            "keep_alive": "2m",
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_ctx": opts.num_ctx,
                "num_predict": 192
            }
        });
        let resp = http_post_json(&format!("{base_url}/api/chat"), &req)?;
        let content = resp
            .pointer("/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let thinking = resp
            .pointer("/message/thinking")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        if thinking.is_empty() && (probe.checker)(content) {
            probes_passed += 1;
        }

        let eval_count = resp
            .get("eval_count")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let eval_dur_ns = resp
            .get("eval_duration")
            .and_then(|v| v.as_f64())
            .unwrap_or(1_000_000_000.0)
            .max(1.0);
        let prompt_count = resp
            .get("prompt_eval_count")
            .and_then(|v| v.as_f64())
            .unwrap_or(16.0);
        let prompt_dur_ns = resp
            .get("prompt_eval_duration")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000_000.0)
            .max(1.0);

        decode_rates.push(eval_count / (eval_dur_ns / 1_000_000_000.0));
        prefill_rates.push(prompt_count / (prompt_dur_ns / 1_000_000_000.0));
    }

    let avg_decode_tok_s = round2(decode_rates.iter().sum::<f64>() / decode_rates.len() as f64);
    let peak_decode_tok_s = round2(
        decode_rates
            .iter()
            .copied()
            .fold(avg_decode_tok_s, f64::max),
    );
    let peak_prefill_tok_s = round2(prefill_rates.iter().copied().fold(1.0_f64, f64::max));

    let recorded_at_utc = now_utc_iso8601();

    let mut run = BenchmarkRunV2 {
        run_id: "comm-pending0000".to_string(),
        source: RunSource::CommunityVerified,
        model_id: opts.model_id.to_string(),
        verified_gguf_sha256: Some(verified_gguf_sha256),
        hw_tier,
        gpu_sku,
        gpu_vram_mib,
        vram_used_mib: vram_used_mib.min(gpu_vram_mib),
        residency_mode,
        gpu_offload_pct: round2(gpu_offload_pct),
        excluded_from_speed_ranking,
        num_ctx_tested: opts.num_ctx,
        peak_decode_tok_s,
        avg_decode_tok_s,
        peak_prefill_tok_s,
        recorded_at_utc,
    };

    let sha12 = compute_run_sha256_12(&run);
    run.run_id = format!("comm-{sha12}");

    verify_run_struct(
        &run,
        catalog_opt.as_ref().map(|c| c.models.as_slice()),
        &gpu_specs,
        false,
    )?;

    let pretty = serde_json::to_string_pretty(&run).map_err(|source| BenchError::Json {
        context: "serialize local benchmark run".to_string(),
        source,
    })?;
    scan_opsec_text(&pretty)?;

    let output_file = match (opts.output_path, out_dir) {
        (Some(p), _) => p.to_path_buf(),
        (None, Some(dir)) => dir.join(format!("{sha12}.json")),
        (None, None) => PathBuf::from(format!("benchmark_run_{sha12}.json")),
    };
    if let Some(parent) = output_file.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|source| BenchError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }
    fs::write(&output_file, format!("{pretty}\n")).map_err(|source| BenchError::Io {
        path: output_file.clone(),
        source,
    })?;

    let issue_url = build_github_issue_url(&run, &pretty);

    Ok(LocalBenchmarkOutcome {
        run,
        output_file,
        issue_url,
        probes_passed,
        probes_total: prompts.len(),
    })
}

fn extract_local_model_digest(tags_json: &Value, base_url: &str, model_id: &str) -> Result<String> {
    // Prefer /api/show modelfile FROM sha256-<hex> blob digest if available; fallback to /api/tags digest
    if let Ok(show) = http_post_json(
        &format!("{base_url}/api/show"),
        &json!({ "model": model_id }),
    ) {
        if let Some(mf) = show.get("modelfile").and_then(|v| v.as_str()) {
            for line in mf.lines() {
                if let Some(idx) = line.find("sha256-") {
                    let candidate = &line[idx + 7..];
                    if candidate.len() >= 64
                        && candidate[..64].chars().all(|c| c.is_ascii_hexdigit())
                    {
                        return Ok(candidate[..64].to_ascii_lowercase());
                    }
                }
            }
        }
    }

    let models = tags_json
        .get("models")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            BenchError::Schema("Local Ollama /api/tags missing 'models' array".to_string())
        })?;

    for m in models {
        let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if name == model_id || format!("{name}:latest") == model_id {
            if let Some(d) = m.get("digest").and_then(|v| v.as_str()) {
                let clean = d.strip_prefix("sha256:").unwrap_or(d);
                if clean.len() == 64 && clean.chars().all(|c| c.is_ascii_hexdigit()) {
                    return Ok(clean.to_ascii_lowercase());
                }
            }
        }
    }

    Err(BenchError::Registry(format!(
        "Model '{model_id}' not found in local Ollama ({base_url}/api/tags). Run `ollama pull {model_id}` first."
    )))
}

fn parse_ps_residency(ps_json: &Value, model_id: &str) -> (u64, u64) {
    if let Some(arr) = ps_json.get("models").and_then(|v| v.as_array()) {
        for m in arr {
            let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if name == model_id || name.starts_with(model_id) {
                let sz = m.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                let sz_vram = m.get("size_vram").and_then(|v| v.as_u64()).unwrap_or(sz);
                return (sz, sz_vram);
            }
        }
    }
    (0, 0)
}

fn resolve_local_gpu(
    gpu_id: Option<&str>,
    gpu_specs: &[GpuSpecV2],
    vram_used_mib: u32,
) -> Result<(String, u32, HardwareTier, bool)> {
    if let Some(gid) = gpu_id {
        let spec = match_gpu_spec(gid, gpu_specs).ok_or_else(|| {
            BenchError::Schema(format!(
                "Unknown --gpu-id '{gid}'. Check data/schema/gpu_specs.v2.json for valid IDs."
            ))
        })?;
        let is_unified = spec.hw_tier == HardwareTier::TierUnifiedApu || spec.backend == "metal";
        return Ok((spec.name.clone(), spec.vram_mib, spec.hw_tier, is_unified));
    }

    // Attempt clean nvidia-smi auto-detection without leaking any hostname/serial
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let line = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = line.lines().next() {
                if let Some((raw_name, raw_mib)) = first.split_once(',') {
                    if let Some(spec) = match_gpu_spec(raw_name.trim(), gpu_specs) {
                        return Ok((
                            spec.name.clone(),
                            spec.vram_mib,
                            spec.hw_tier,
                            spec.hw_tier == HardwareTier::TierUnifiedApu || spec.backend == "metal",
                        ));
                    }
                    let parsed_mib = raw_mib.trim().parse::<u32>().unwrap_or(16_384).max(1024);
                    let tier = infer_tier_from_mib(parsed_mib);
                    return Ok((raw_name.trim().to_string(), parsed_mib, tier, false));
                }
            }
        }
    }

    // Fallback to consumer 16GB preset if gpu_specs present
    if let Some(spec) = match_gpu_spec("rtx5080-16g", gpu_specs) {
        if vram_used_mib <= spec.vram_mib {
            return Ok((spec.name.clone(), spec.vram_mib, spec.hw_tier, false));
        }
    }

    Err(BenchError::Schema(
        "Could not auto-detect GPU via nvidia-smi; pass --gpu-id <id> from gpu_specs.v2.json"
            .to_string(),
    ))
}

fn infer_tier_from_mib(mib: u32) -> HardwareTier {
    if mib <= 15_600 {
        HardwareTier::TierEntry8g15g
    } else if mib <= 17_000 {
        HardwareTier::TierConsumer16g
    } else if mib <= 34_000 {
        HardwareTier::TierProsumer24g32g
    } else if mib <= 52_000 {
        HardwareTier::TierDc40g48g
    } else {
        HardwareTier::TierDc80g96g
    }
}

pub fn build_github_issue_url(run: &BenchmarkRunV2, pretty_json: &str) -> String {
    let title = format!(
        "[Benchmark v2] {} on {} ({:.1} tok/s)",
        run.model_id, run.gpu_sku, run.avg_decode_tok_s
    );
    let body =
        format!("### Verified Community Benchmark Submission\n\n```json\n{pretty_json}\n```\n");
    format!(
        "https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/issues/new?labels=community-benchmark&title={}&body={}",
        percent_encode(&title),
        percent_encode(&body)
    )
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push_str(&format!("{b:02X}"));
        }
    }
    out
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::{format_unix_utc_iso8601, now_utc_iso8601};

    #[test]
    fn civil_from_days_formats_epoch_leap_years_and_utc_timestamps() {
        assert_eq!(format_unix_utc_iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_utc_iso8601(951_868_799), "2000-02-29T23:59:59Z");
        assert_eq!(
            format_unix_utc_iso8601(1_709_210_096),
            "2024-02-29T12:34:56Z"
        );
        assert_eq!(
            format_unix_utc_iso8601(1_798_290_717),
            "2026-12-26T13:11:57Z"
        );

        let live = now_utc_iso8601();
        assert_eq!(live.len(), 20);
        assert!(live.ends_with('Z'));
        assert_eq!(&live[10..11], "T");
    }
}
