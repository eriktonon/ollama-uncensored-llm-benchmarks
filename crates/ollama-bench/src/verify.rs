use crate::error::{BenchError, Result};
use crate::http::http_get_json;
use crate::schema::{
    BenchmarkRunV2, CatalogModelV2, GpuSpecV2, HardwareTier, Modality, ResidencyMode, RunSource,
};
use regex::Regex;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub run_id: String,
    pub model_id: String,
    pub matched_gpu_id: Option<String>,
    pub ceiling_tok_s: Option<f64>,
    pub content_sha256_12: String,
    pub written_inbox_path: Option<PathBuf>,
}

struct OpsecMatchers {
    run_id_re: Regex,
    model_id_re: Regex,
    iso_utc_re: Regex,
    sha256_re: Regex,
    rfc1918_192: Regex,
    rfc1918_10: Regex,
    rfc1918_172: Regex,
    cgnat_100: Regex,
    unix_home: Regex,
    win_users: Regex,
    email: Regex,
    secret_token: Regex,
    internal_markers: Regex,
}

fn matchers() -> &'static OpsecMatchers {
    static INSTANCE: OnceLock<OpsecMatchers> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        // Every regex here is a compile-time constant string literal verified in unit tests.
        let compile = |pat: &str| {
            Regex::new(pat).unwrap_or_else(|e| panic!("invalid static regex {pat}: {e}"))
        };
        let internal_pat = concat!(
            r"(?i)(?:",
            "pe-", "agents", "-ibm|",
            "opn", "sense|",
            "prox", "mox_vm|",
            "tonon", "-vault|",
            "savi", "ynt|",
            "homelab", r"\.exe|",
            "homelab", r"\s+copilot|",
            "homelab", r"\s+jarvis|",
            "turco", "poles|",
            "preceptor", r"\s+os",
            r")"
        );
        OpsecMatchers {
            run_id_re: compile(r"^[a-z0-9][a-z0-9._:-]{7,63}$"),
            model_id_re: compile(r"^eriktonon/[a-z0-9._-]+(:[a-z0-9._-]+)?$"),
            iso_utc_re: compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$"),
            sha256_re: compile(r"^(?:sha256:)?[0-9a-f]{64}$"),
            rfc1918_192: compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b"),
            rfc1918_10: compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
            rfc1918_172: compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"),
            cgnat_100: compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),
            unix_home: compile(
                r"(?i)(?:/home/[a-z0-9_.-]+|/Users/[a-z0-9_.-]+|/root/[a-z0-9_.-]+)",
            ),
            win_users: compile(r"(?i)[a-z]:(?:\\|/)Users(?:\\|/)[a-z0-9_.-]+"),
            email: compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            secret_token: compile(
                r"\b(?:ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|glpat-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b",
            ),
            internal_markers: compile(internal_pat),
        }
    })
}

/// Extracts JSON payload either directly or from a GitHub Issue Markdown fenced ```json block.
pub fn extract_json_payload(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        return trimmed;
    }
    if let Some(fence_start) = trimmed.find("```json") {
        let after = &trimmed[fence_start + 7..];
        if let Some(fence_end) = after.find("```") {
            return after[..fence_end].trim();
        }
    }
    if let Some(fence_start) = trimmed.find("```") {
        let after = &trimmed[fence_start + 3..];
        if let Some(nl) = after.find('\n') {
            let body = &after[nl + 1..];
            if let Some(fence_end) = body.find("```") {
                return body[..fence_end].trim();
            }
        }
    }
    trimmed
}

/// Gate 5 — Fail-Closed OPSEC, Zero-PII & RFC1918 scanner.
pub fn scan_opsec_text(raw: &str) -> Result<()> {
    let m = matchers();
    if let Some(hit) = m.rfc1918_192.find(raw) {
        return Err(BenchError::Opsec(format!(
            "RFC1918 private address detected ('{}')",
            hit.as_str()
        )));
    }
    if let Some(hit) = m.rfc1918_10.find(raw) {
        return Err(BenchError::Opsec(format!(
            "RFC1918 10/8 private address detected ('{}')",
            hit.as_str()
        )));
    }
    if let Some(hit) = m.rfc1918_172.find(raw) {
        return Err(BenchError::Opsec(format!(
            "RFC1918 172.16/12 private address detected ('{}')",
            hit.as_str()
        )));
    }
    if let Some(hit) = m.cgnat_100.find(raw) {
        return Err(BenchError::Opsec(format!(
            "CGNAT/Tailscale private address detected ('{}')",
            hit.as_str()
        )));
    }
    if let Some(hit) = m.unix_home.find(raw) {
        return Err(BenchError::Opsec(format!(
            "Local Unix user path detected ('{}')",
            hit.as_str()
        )));
    }
    if let Some(hit) = m.win_users.find(raw) {
        return Err(BenchError::Opsec(format!(
            "Local Windows user path detected ('{}')",
            hit.as_str()
        )));
    }
    if let Some(hit) = m.email.find(raw) {
        return Err(BenchError::Opsec(format!(
            "Email PII detected ('{}')",
            hit.as_str()
        )));
    }
    if let Some(hit) = m.secret_token.find(raw) {
        return Err(BenchError::Opsec(format!(
            "Credential/API token prefix detected ('{}...')",
            &hit.as_str()[..hit.as_str().len().min(8)]
        )));
    }
    if let Some(hit) = m.internal_markers.find(raw) {
        return Err(BenchError::Opsec(format!(
            "Internal workspace identifier blocked ('{}')",
            hit.as_str()
        )));
    }
    Ok(())
}

const EXPLICIT_GPU_ALIASES: &[(&str, &str)] = &[
    ("nvidia geforce rtx 4060", "rtx4060-8g"),
    ("nvidia geforce rtx 4060 8g", "rtx4060-8g"),
    ("nvidia geforce rtx 3060", "rtx3060-12g"),
    ("nvidia geforce rtx 3060 12g", "rtx3060-12g"),
    ("nvidia geforce rtx 4070", "rtx4070-12g"),
    ("nvidia geforce rtx 4070 12g", "rtx4070-12g"),
    ("tesla t4", "tesla-t4-15g"),
    ("nvidia tesla t4", "tesla-t4-15g"),
    ("nvidia geforce rtx 4060 ti", "rtx4060ti-16g"),
    ("nvidia geforce rtx 4060 ti 16g", "rtx4060ti-16g"),
    ("nvidia geforce rtx 4080", "rtx4080-16g"),
    ("nvidia geforce rtx 4080 super", "rtx4080-16g"),
    ("nvidia geforce rtx 4080 super 16gb", "rtx4080-16g"),
    ("nvidia geforce rtx 5080", "rtx5080-16g"),
    ("nvidia geforce rtx 5080 16gb", "rtx5080-16g"),
    ("nvidia l4", "nvidia-l4-24g"),
    ("nvidia l4 24g", "nvidia-l4-24g"),
    ("nvidia geforce rtx 3090", "rtx3090-24g"),
    ("nvidia geforce rtx 3090 ti", "rtx3090-24g"),
    ("nvidia geforce rtx 4090", "rtx4090-24g"),
    ("nvidia geforce rtx 4090 24g", "rtx4090-24g"),
    ("amd radeon rx 7900 xtx", "rx7900xtx-24g"),
    ("nvidia geforce rtx 5090", "rtx5090-32g"),
    ("nvidia geforce rtx 5090 32gb", "rtx5090-32g"),
    ("apple m4 pro", "mac-m4pro-24g"),
    ("apple m4 pro 24gb", "mac-m4pro-24g"),
    ("apple m4 max 36gb", "mac-m4max-36g"),
    ("apple m4 max 64gb", "mac-m4max-64g"),
    ("apple m3 max 64gb", "mac-m4max-64g"),
    ("apple m4 max 128gb", "mac-ultra-128g"),
    ("apple m3 ultra 128gb", "mac-ultra-128g"),
    ("apple m2 ultra 128gb", "mac-ultra-128g"),
    ("amd ryzen ai max+ 395", "strix-halo-128g"),
    ("amd ryzen ai max+ 395 128gb", "strix-halo-128g"),
    ("nvidia a100-pcie-40gb", "a100-40g"),
    ("nvidia a100 40gb", "a100-40g"),
    ("nvidia l40s", "l40s-48g"),
    ("nvidia a100-pcie-80gb", "a100-80g"),
    ("nvidia a100 80gb", "a100-80g"),
    ("nvidia a100 80gb pcie", "a100-80g"),
    ("nvidia h100 80gb", "h100-80g"),
    ("nvidia h100 pcie", "h100-80g"),
    ("nvidia h100-sxm5-80gb", "h100-80g"),
    ("nvidia h100 sxm5 80gb", "h100-80g"),
    ("nvidia rtx pro 6000 blackwell", "blackwell-96g"),
    (
        "nvidia rtx pro 6000 blackwell server edition",
        "blackwell-96g",
    ),
    (
        "nvidia rtx pro 6000 blackwell workstation edition",
        "blackwell-96g",
    ),
];

/// Matches a GPU SKU strictly by exact case-insensitive `gpu.id`, `gpu.name`, or an explicit
/// full alias entry (never substring `.contains()`, preventing short/spoofed SKU hijacking).
pub fn match_gpu_spec<'a>(gpu_sku: &str, specs: &'a [GpuSpecV2]) -> Option<&'a GpuSpecV2> {
    let needle = gpu_sku
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    if needle.len() < 3 {
        return None;
    }

    if let Some(exact) = specs
        .iter()
        .find(|g| g.id.eq_ignore_ascii_case(&needle) || g.name.eq_ignore_ascii_case(&needle))
    {
        return Some(exact);
    }

    if let Some((_, canonical_id)) = EXPLICIT_GPU_ALIASES
        .iter()
        .find(|(alias, _)| *alias == needle)
    {
        return specs.iter().find(|g| g.id == *canonical_id);
    }

    None
}

/// Computes active weight bytes in GB per decoded token for Roofline bandwidth physics validation.
pub fn active_weight_bytes_gb(model: &CatalogModelV2) -> f64 {
    match model.modality {
        Modality::DitHybrid => model.disk_gb.max(0.5),
        Modality::Llm | Modality::Vlm => {
            if model.params_total_b <= 0.0 || model.disk_gb <= 0.0 {
                return 1.0;
            }
            let bytes_per_param = (model.disk_gb / model.params_total_b).clamp(0.22, 2.2);
            (model.params_active_b * bytes_per_param).max(0.30)
        }
    }
}

/// Computes deterministic 12-hex content hash for a `BenchmarkRunV2`.
pub fn compute_run_sha256_12(run: &BenchmarkRunV2) -> String {
    let mut hasher = Sha256::new();
    let canonical = format!(
        "{}|{}|{}|{}|{}|{:.2}|{:.2}|{:.2}|{}",
        run.model_id,
        run.verified_gguf_sha256.as_deref().unwrap_or("none"),
        run.gpu_sku,
        run.gpu_vram_mib,
        run.num_ctx_tested,
        run.gpu_offload_pct,
        run.avg_decode_tok_s,
        run.peak_decode_tok_s,
        run.recorded_at_utc
    );
    hasher.update(canonical.as_bytes());
    let digest = hex::encode(hasher.finalize());
    digest[..12].to_string()
}

/// Verifies a raw JSON string against all 5 CI gates and optionally writes to `inbox_dir`.
pub fn verify_run_payload(
    raw_input: &str,
    catalog: Option<&[CatalogModelV2]>,
    gpu_specs: &[GpuSpecV2],
    check_registry: bool,
    write_inbox: Option<&Path>,
) -> Result<VerifyReport> {
    // Gate 5 (Pre-parse raw scan): Fail-Closed OPSEC/Zero-PII before even trusting JSON structure.
    scan_opsec_text(raw_input)?;

    let json_slice = extract_json_payload(raw_input);
    let mut run: BenchmarkRunV2 =
        serde_json::from_str(json_slice).map_err(|source| BenchError::Json {
            context: "BenchmarkRunV2".to_string(),
            source,
        })?;

    if write_inbox.is_some() && run.source != RunSource::CommunityVerified {
        return Err(BenchError::Schema(
            "Community inbox intake (--write-inbox) requires source='community_verified'"
                .to_string(),
        ));
    }

    verify_run_struct(&run, catalog, gpu_specs, check_registry)?;

    let mut sha12 = compute_run_sha256_12(&run);
    let mut written_inbox_path = None;
    if let Some(dir) = write_inbox {
        let matched_gpu = match_gpu_spec(&run.gpu_sku, gpu_specs).ok_or_else(|| {
            BenchError::Roofline(format!(
                "GPU SKU '{}' does not match any verified entry in gpu_specs.v2.json",
                run.gpu_sku
            ))
        })?;
        // Normalize gpu_sku to canonical hardware name, recompute content hash, and unconditionally enforce comm-<sha12>.
        run.gpu_sku = matched_gpu.name.clone();
        sha12 = compute_run_sha256_12(&run);
        run.run_id = format!("comm-{sha12}");

        verify_run_struct(&run, catalog, gpu_specs, false)?;

        fs::create_dir_all(dir).map_err(|source| BenchError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let out_path = dir.join(format!("{sha12}.json"));
        let pretty = serde_json::to_string_pretty(&run).map_err(|source| BenchError::Json {
            context: "serialize verified inbox run".to_string(),
            source,
        })?;
        scan_opsec_text(&pretty)?;
        fs::write(&out_path, format!("{pretty}\n")).map_err(|source| BenchError::Io {
            path: out_path.clone(),
            source,
        })?;
        written_inbox_path = Some(out_path);
    }

    let matched_gpu = match_gpu_spec(&run.gpu_sku, gpu_specs);
    let matched_model = catalog.and_then(|cat| cat.iter().find(|m| m.model_id == run.model_id));
    let ceiling_tok_s = match (matched_gpu, matched_model) {
        (Some(g), Some(m)) => Some(1.15 * (g.mem_bw_gbps / active_weight_bytes_gb(m))),
        _ => None,
    };

    Ok(VerifyReport {
        run_id: run.run_id,
        model_id: run.model_id,
        matched_gpu_id: matched_gpu.map(|g| g.id.clone()),
        ceiling_tok_s,
        content_sha256_12: sha12,
        written_inbox_path,
    })
}

/// Validates an already-deserialized `BenchmarkRunV2` against Gates 1..5.
pub fn verify_run_struct(
    run: &BenchmarkRunV2,
    catalog: Option<&[CatalogModelV2]>,
    gpu_specs: &[GpuSpecV2],
    check_registry: bool,
) -> Result<()> {
    let m = matchers();

    // Gate 5 on serialized fields as defense-in-depth
    let serialized = serde_json::to_string(run).map_err(|source| BenchError::Json {
        context: run.run_id.clone(),
        source,
    })?;
    scan_opsec_text(&serialized)?;

    // Gate 1: Schema v2 & eriktonon/* namespace validation
    if !m.run_id_re.is_match(&run.run_id) {
        return Err(BenchError::Schema(format!(
            "run_id '{}' violates pattern '^[a-z0-9][a-z0-9._:-]{{7,63}}$'",
            run.run_id
        )));
    }
    if !m.model_id_re.is_match(&run.model_id) {
        return Err(BenchError::Schema(format!(
            "model_id '{}' violates namespace pattern '^eriktonon/<repo>(:<tag>)?$'",
            run.model_id
        )));
    }
    if !m.iso_utc_re.is_match(&run.recorded_at_utc) {
        return Err(BenchError::Schema(format!(
            "recorded_at_utc '{}' must be ISO-8601 UTC (YYYY-MM-DDTHH:MM:SSZ)",
            run.recorded_at_utc
        )));
    }
    if run.gpu_vram_mib < 1024 {
        return Err(BenchError::Schema(format!(
            "gpu_vram_mib ({}) must be >= 1024",
            run.gpu_vram_mib
        )));
    }
    if run.vram_used_mib < 128 {
        return Err(BenchError::Schema(format!(
            "vram_used_mib ({}) must be >= 128",
            run.vram_used_mib
        )));
    }
    if !(0.0..=100.0).contains(&run.gpu_offload_pct) || !run.gpu_offload_pct.is_finite() {
        return Err(BenchError::Schema(format!(
            "gpu_offload_pct ({}) must be in 0.0..=100.0",
            run.gpu_offload_pct
        )));
    }
    if run.num_ctx_tested < 512 {
        return Err(BenchError::Schema(format!(
            "num_ctx_tested ({}) must be >= 512",
            run.num_ctx_tested
        )));
    }
    if run.avg_decode_tok_s <= 0.0
        || run.peak_decode_tok_s <= 0.0
        || run.peak_prefill_tok_s <= 0.0
        || !run.avg_decode_tok_s.is_finite()
        || !run.peak_decode_tok_s.is_finite()
        || !run.peak_prefill_tok_s.is_finite()
    {
        return Err(BenchError::Schema(
            "decode/prefill tok/s metrics must be finite and > 0".to_string(),
        ));
    }
    if run.peak_decode_tok_s + 0.05 < run.avg_decode_tok_s {
        return Err(BenchError::Schema(format!(
            "peak_decode_tok_s ({:.2}) cannot be lower than avg_decode_tok_s ({:.2})",
            run.peak_decode_tok_s, run.avg_decode_tok_s
        )));
    }

    let matched_model = if let Some(cat) = catalog {
        let found = cat.iter().find(|c| c.model_id == run.model_id);
        if found.is_none() {
            return Err(BenchError::Schema(format!(
                "model_id '{}' is not registered in data/catalog/models.v2.json",
                run.model_id
            )));
        }
        found
    } else {
        None
    };

    // Gate 2: Registry SHA-256 Digest Verification
    if run.source == RunSource::CommunityVerified && run.verified_gguf_sha256.is_none() {
        return Err(BenchError::Registry(
            "community_verified runs MUST provide verified_gguf_sha256".to_string(),
        ));
    }
    if let Some(sha) = &run.verified_gguf_sha256 {
        if !m.sha256_re.is_match(sha) {
            return Err(BenchError::Registry(format!(
                "verified_gguf_sha256 '{}' is not a valid 64-hex SHA-256 digest",
                sha
            )));
        }
        if check_registry {
            verify_digest_against_ollama_registry(&run.model_id, sha)?;
        }
    } else if check_registry {
        return Err(BenchError::Registry(
            "--check-registry requested, but verified_gguf_sha256 is null".to_string(),
        ));
    }

    // Resolve GPU specification for Gate 3 & Gate 4 hardware physics checks
    let matched_gpu = match_gpu_spec(&run.gpu_sku, gpu_specs);
    if (run.source == RunSource::CommunityVerified || !gpu_specs.is_empty())
        && matched_gpu.is_none()
    {
        return Err(BenchError::Roofline(format!(
            "GPU SKU '{}' does not match any verified entry in gpu_specs.v2.json",
            run.gpu_sku
        )));
    }

    // Gate 3: VRAM Residency & Quarantine (AD-2)
    if let Some(gpu) = matched_gpu {
        let min_vram_mib = (gpu.vram_mib as f64) * 0.85;
        let max_vram_mib = (gpu.vram_mib as f64) * 1.05;
        if (run.gpu_vram_mib as f64) < min_vram_mib || (run.gpu_vram_mib as f64) > max_vram_mib {
            return Err(BenchError::Residency(format!(
                "gpu_vram_mib ({}) falls outside verified [0.85x, 1.05x] range [{:.0}, {:.0}] MiB for {}",
                run.gpu_vram_mib, min_vram_mib, max_vram_mib, gpu.name
            )));
        }
        if run.residency_mode == ResidencyMode::UnifiedMemory
            && !(gpu.hw_tier == HardwareTier::TierUnifiedApu || gpu.backend == "metal")
        {
            return Err(BenchError::Residency(format!(
                "residency_mode='unified_memory' is only allowed on tier_unified_apu or metal GPUs (got {} / backend={})",
                gpu.name, gpu.backend
            )));
        }
    }

    if run.gpu_offload_pct == 0.0 {
        if run.residency_mode != ResidencyMode::CpuOnly || !run.excluded_from_speed_ranking {
            return Err(BenchError::Residency(
                "0% GPU offload must be marked residency_mode='cpu_only' and excluded_from_speed_ranking=true".to_string(),
            ));
        }
    } else if run.gpu_offload_pct < 99.0 {
        if run.residency_mode != ResidencyMode::PartialCpuOffload
            || !run.excluded_from_speed_ranking
        {
            return Err(BenchError::Residency(format!(
                "gpu_offload_pct={:.1}% (< 99%) must be marked residency_mode='partial_cpu_offload' and excluded_from_speed_ranking=true",
                run.gpu_offload_pct
            )));
        }
    } else {
        if !matches!(
            run.residency_mode,
            ResidencyMode::FullVram | ResidencyMode::UnifiedMemory
        ) {
            return Err(BenchError::Residency(format!(
                "gpu_offload_pct={:.1}% (>= 99%) requires residency_mode 'full_vram' or 'unified_memory'",
                run.gpu_offload_pct
            )));
        }
        if run.vram_used_mib > run.gpu_vram_mib {
            return Err(BenchError::Residency(format!(
                "{} run claims vram_used_mib ({}) > physical gpu_vram_mib ({})",
                run.residency_mode.as_str(),
                run.vram_used_mib,
                run.gpu_vram_mib
            )));
        }
        if let Some(cm) = matched_model {
            let min_weight_mib = cm.disk_gb * 1024.0 * 0.85;
            if min_weight_mib > run.gpu_vram_mib as f64 {
                return Err(BenchError::Residency(format!(
                    "model '{}' requires {:.1} GB disk weights (~{:.0} MiB min) which cannot fit {} in {} MiB GPU",
                    run.model_id,
                    cm.disk_gb,
                    min_weight_mib,
                    run.residency_mode.as_str(),
                    run.gpu_vram_mib
                )));
            }
        }
    }

    // Gate 4: Roofline 1.15x Memory Bandwidth Physics Ceiling (AD-4)
    if let Some(gpu) = matched_gpu {
        if run.hw_tier != gpu.hw_tier {
            return Err(BenchError::Schema(format!(
                "run hw_tier '{}' does not match GPU '{}' tier '{}'",
                run.hw_tier.as_str(),
                gpu.name,
                gpu.hw_tier.as_str()
            )));
        }
        if run.peak_decode_tok_s < run.avg_decode_tok_s * 0.90 {
            return Err(BenchError::Roofline(format!(
                "peak_decode_tok_s ({:.2}) is below 0.90x avg_decode_tok_s ({:.2})",
                run.peak_decode_tok_s, run.avg_decode_tok_s
            )));
        }
        if let Some(cm) = matched_model {
            let active_gb = active_weight_bytes_gb(cm);
            let ceiling_tok_s = 1.15 * (gpu.mem_bw_gbps / active_gb);
            let peak_ceiling_tok_s = ceiling_tok_s * 1.15;
            if run.avg_decode_tok_s > ceiling_tok_s {
                return Err(BenchError::Roofline(format!(
                    "avg_decode_tok_s ({:.2} tok/s) exceeds 1.15x Roofline bandwidth ceiling ({:.2} tok/s) for {} ({:.1} GB/s / {:.2} GB active weights)",
                    run.avg_decode_tok_s, ceiling_tok_s, gpu.name, gpu.mem_bw_gbps, active_gb
                )));
            }
            if run.peak_decode_tok_s > peak_ceiling_tok_s {
                return Err(BenchError::Roofline(format!(
                    "peak_decode_tok_s ({:.2} tok/s) exceeds peak Roofline bandwidth ceiling ({:.2} tok/s) for {} ({:.1} GB/s / {:.2} GB active weights)",
                    run.peak_decode_tok_s, peak_ceiling_tok_s, gpu.name, gpu.mem_bw_gbps, active_gb
                )));
            }
        }
    }

    Ok(())
}

pub fn verify_digest_against_ollama_registry(model_id: &str, expected_sha: &str) -> Result<()> {
    let without_ns = model_id
        .strip_prefix("eriktonon/")
        .ok_or_else(|| BenchError::Registry(format!("Invalid namespace in '{model_id}'")))?;
    let (repo, tag) = match without_ns.split_once(':') {
        Some((r, t)) => (r, t),
        None => (without_ns, "latest"),
    };
    let url = format!("https://registry.ollama.ai/v2/eriktonon/{repo}/manifests/{tag}");
    let manifest = http_get_json(
        &url,
        Some("application/vnd.docker.distribution.manifest.v2+json"),
    )?;
    let layers = manifest
        .get("layers")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            BenchError::Registry(format!("Registry manifest at {url} missing 'layers' array"))
        })?;

    let remote_digest = layers
        .iter()
        .find(|l| {
            l.get("mediaType").and_then(|v| v.as_str())
                == Some("application/vnd.ollama.image.model")
        })
        .and_then(|l| l.get("digest").and_then(|v| v.as_str()))
        .ok_or_else(|| {
            BenchError::Registry(format!(
                "Registry manifest at {url} has no 'application/vnd.ollama.image.model' layer"
            ))
        })?;

    let exp_hex = expected_sha.strip_prefix("sha256:").unwrap_or(expected_sha);
    let rem_hex = remote_digest
        .strip_prefix("sha256:")
        .unwrap_or(remote_digest);
    if !exp_hex.eq_ignore_ascii_case(rem_hex) {
        return Err(BenchError::Registry(format!(
            "GGUF digest mismatch for {model_id}: submitted sha256:{exp_hex} != registry sha256:{rem_hex}"
        )));
    }
    Ok(())
}
