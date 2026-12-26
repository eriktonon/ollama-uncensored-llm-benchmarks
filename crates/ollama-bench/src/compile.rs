use crate::error::{BenchError, Result};
use crate::schema::{
    BenchmarkRunV2, BundleSummaryV2, CanonicalBundleV2, CatalogFileV2, GpuSpecV2, Modality,
    RunSource, SpecializationMatrixFileV2,
};
use crate::svg::generate_all_svgs;
use crate::verify::{scan_opsec_text, verify_run_struct};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct CompileReport {
    pub canonical_json_path: PathBuf,
    pub flat_csv_path: PathBuf,
    pub canonical_bytes: usize,
    pub total_models: usize,
    pub total_runs: usize,
    pub generated_assets: Vec<PathBuf>,
}

pub fn compile_repository(repo_root: &Path, sync_web: bool) -> Result<CompileReport> {
    let data_dir = repo_root.join("data");
    let catalog_path = data_dir.join("catalog/models.v2.json");
    let official_runs_path = data_dir.join("runs/official/official_runs.v2.json");
    let community_dir = data_dir.join("runs/community");
    let scenarios_path = data_dir.join("scenarios/specialization_matrix.v2.json");
    let gpu_specs_path = data_dir.join("schema/gpu_specs.v2.json");

    let catalog_file: CatalogFileV2 = read_typed_json(&catalog_path)?;
    let official_runs: Vec<BenchmarkRunV2> = read_typed_json(&official_runs_path)?;
    let spec_matrix: SpecializationMatrixFileV2 = read_typed_json(&scenarios_path)?;
    let gpu_specs: Vec<GpuSpecV2> = read_typed_json(&gpu_specs_path)?;

    // Load community runs in deterministic filename order
    let mut community_runs: Vec<BenchmarkRunV2> = Vec::new();
    if community_dir.is_dir() {
        let mut paths: Vec<PathBuf> = fs::read_dir(&community_dir)
            .map_err(|source| BenchError::Io {
                path: community_dir.clone(),
                source,
            })?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        paths.sort();

        for p in paths {
            let run: BenchmarkRunV2 = read_typed_json(&p)?;
            if run.source != RunSource::CommunityVerified {
                return Err(BenchError::Schema(format!(
                    "Community inbox file '{}' must have source='community_verified'",
                    p.display()
                )));
            }
            community_runs.push(run);
        }
    }

    // Merge RouterBench scores into models deterministically
    let rb_by_id: HashMap<&str, _> = spec_matrix
        .model_scores
        .iter()
        .map(|s| (s.model_id.as_str(), s))
        .collect();

    let mut models = catalog_file.models;
    for m in &mut models {
        if let Some(rb) = rb_by_id.get(m.model_id.as_str()) {
            m.quality.routerbench_index = Some(rb.routerbench_index);
            m.quality.avg_scenario_score = Some(rb.avg_scenario_score);
            m.quality.scenario_scores = rb.scenario_scores.clone();
        }
    }

    // Combine and validate all runs against Gates 1..5
    let mut all_runs = Vec::with_capacity(official_runs.len() + community_runs.len());
    all_runs.extend(official_runs);
    all_runs.extend(community_runs);

    let mut seen_run_ids = HashSet::with_capacity(all_runs.len());
    for run in &all_runs {
        if !seen_run_ids.insert(run.run_id.as_str()) {
            return Err(BenchError::Schema(format!(
                "Duplicate run_id '{}' detected across official/community runs",
                run.run_id
            )));
        }
        verify_run_struct(run, Some(&models), &gpu_specs, false)?;
    }

    let run_speed_by_id: HashMap<&str, f64> = all_runs
        .iter()
        .map(|r| (r.run_id.as_str(), r.avg_decode_tok_s))
        .collect();

    // Validate model invariants & foreign keys
    let mut seen_model_ids = HashSet::with_capacity(models.len());
    let mut unique_repos = HashSet::new();
    for m in &models {
        if !seen_model_ids.insert(m.model_id.clone()) {
            return Err(BenchError::Schema(format!(
                "Duplicate model_id '{}' in models.v2.json",
                m.model_id
            )));
        }
        if !run_speed_by_id.contains_key(m.primary_run_id.as_str()) {
            return Err(BenchError::Schema(format!(
                "Model '{}' references unknown primary_run_id '{}'",
                m.model_id, m.primary_run_id
            )));
        }
        if m.params_total_b <= 0.0 || m.params_active_b <= 0.0 || m.base_vram_gb <= 0.0 {
            return Err(BenchError::Schema(format!(
                "Model '{}' has non-positive parameter or VRAM values",
                m.model_id
            )));
        }
        if m.context_max_tokens < 1024 || m.context_tested_tokens < 1024 {
            return Err(BenchError::Schema(format!(
                "Model '{}' context tokens must be >= 1024",
                m.model_id
            )));
        }
        unique_repos.insert(m.repo_slug.clone());
    }

    // Validate routing preset foreign keys
    for preset in &spec_matrix.routing_presets {
        if !seen_model_ids.contains(&preset.recommended_datacenter) {
            return Err(BenchError::Schema(format!(
                "Routing preset '{}' references unknown recommended_datacenter '{}'",
                preset.id, preset.recommended_datacenter
            )));
        }
        if !seen_model_ids.contains(&preset.recommended_consumer_16g) {
            return Err(BenchError::Schema(format!(
                "Routing preset '{}' references unknown recommended_consumer_16g '{}'",
                preset.id, preset.recommended_consumer_16g
            )));
        }
    }

    // Deterministic ordering: LLM/VLM first (sorted by precision DESC, hallucination ASC, speed DESC), then DiT
    models.sort_by(|a, b| {
        let a_dit = a.modality == Modality::DitHybrid;
        let b_dit = b.modality == Modality::DitHybrid;
        a_dit
            .cmp(&b_dit)
            .then_with(|| b.quality.precision_pct.total_cmp(&a.quality.precision_pct))
            .then_with(|| {
                a.quality
                    .hallucination_rate_pct
                    .total_cmp(&b.quality.hallucination_rate_pct)
            })
            .then_with(|| {
                let sa = run_speed_by_id
                    .get(a.primary_run_id.as_str())
                    .copied()
                    .unwrap_or(0.0);
                let sb = run_speed_by_id
                    .get(b.primary_run_id.as_str())
                    .copied()
                    .unwrap_or(0.0);
                sb.total_cmp(&sa)
            })
            .then_with(|| a.model_id.cmp(&b.model_id))
    });

    all_runs.sort_by(|a, b| {
        let a_comm = a.source == RunSource::CommunityVerified;
        let b_comm = b.source == RunSource::CommunityVerified;
        a_comm.cmp(&b_comm).then_with(|| a.run_id.cmp(&b.run_id))
    });

    // Deterministic timestamp derived from latest recorded telemetry (ensures git diff --exit-code idempotency)
    let generated_at_utc = all_runs
        .iter()
        .map(|r| r.recorded_at_utc.as_str())
        .chain(std::iter::once(spec_matrix.generated_at_utc.as_str()))
        .max()
        .unwrap_or("2026-12-24T22:44:58Z")
        .to_string();

    let total_dit = models
        .iter()
        .filter(|m| m.modality == Modality::DitHybrid)
        .count();
    let total_llm_vlm = models.len() - total_dit;
    let total_official_runs = all_runs
        .iter()
        .filter(|r| r.source == RunSource::OfficialFoundry)
        .count();
    let total_community_runs = all_runs
        .iter()
        .filter(|r| r.source == RunSource::CommunityVerified)
        .count();
    let total_ollama_repos = unique_repos.len().max(catalog_file.published_ollama_repos);

    let bundle = CanonicalBundleV2 {
        schema_version: "2.0.0".to_string(),
        generated_at_utc,
        namespace: "eriktonon".to_string(),
        hub_url: "https://ollama.com/eriktonon".to_string(),
        repo_url: "https://github.com/eriktonon/ollama-uncensored-llm-benchmarks".to_string(),
        explorer_url: "https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/".to_string(),
        summary: BundleSummaryV2 {
            total_ollama_repos,
            total_images_tested: models.len(),
            total_llm_vlm_models: total_llm_vlm,
            total_dit_image_models: total_dit,
            total_official_runs,
            total_community_runs,
            total_routerbench_models: spec_matrix.model_scores.len(),
            total_routerbench_scenarios: spec_matrix.scenarios.len(),
        },
        gpu_presets: gpu_specs,
        scenarios: spec_matrix.scenarios,
        routing_presets: spec_matrix.routing_presets,
        models,
        runs: all_runs,
        multimodal_suite: catalog_file.multimodal_suite,
    };

    let dist_dir = data_dir.join("dist");
    fs::create_dir_all(&dist_dir).map_err(|source| BenchError::Io {
        path: dist_dir.clone(),
        source,
    })?;

    let canonical_json =
        serde_json::to_string_pretty(&bundle).map_err(|source| BenchError::Json {
            context: "CanonicalBundleV2".to_string(),
            source,
        })?;
    scan_opsec_text(&canonical_json)?;

    let canonical_json_path = dist_dir.join("benchmarks.canonical.v2.json");
    let final_json = format!("{canonical_json}\n");
    let canonical_bytes = final_json.len();
    fs::write(&canonical_json_path, &final_json).map_err(|source| BenchError::Io {
        path: canonical_json_path.clone(),
        source,
    })?;

    let csv_content = render_flat_csv(&bundle);
    scan_opsec_text(&csv_content)?;
    let flat_csv_path = dist_dir.join("benchmarks.flat.v2.csv");
    fs::write(&flat_csv_path, csv_content).map_err(|source| BenchError::Io {
        path: flat_csv_path.clone(),
        source,
    })?;

    if sync_web {
        let web_data_dir = repo_root.join("web/public/data");
        fs::create_dir_all(&web_data_dir).map_err(|source| BenchError::Io {
            path: web_data_dir.clone(),
            source,
        })?;
        let web_json_path = web_data_dir.join("benchmarks.canonical.v2.json");
        fs::write(&web_json_path, &final_json).map_err(|source| BenchError::Io {
            path: web_json_path,
            source,
        })?;
    }

    let generated_assets = generate_all_svgs(&bundle, &repo_root.join("assets"))?;

    Ok(CompileReport {
        canonical_json_path,
        flat_csv_path,
        canonical_bytes,
        total_models: bundle.models.len(),
        total_runs: bundle.runs.len(),
        generated_assets,
    })
}

fn read_typed_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let raw = fs::read_to_string(path).map_err(|source| BenchError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    scan_opsec_text(&raw)?;
    serde_json::from_str(&raw).map_err(|source| BenchError::Json {
        context: path.display().to_string(),
        source,
    })
}

fn render_flat_csv(bundle: &CanonicalBundleV2) -> String {
    let run_by_id: HashMap<&str, &BenchmarkRunV2> =
        bundle.runs.iter().map(|r| (r.run_id.as_str(), r)).collect();

    let mut out = String::with_capacity(16_384);
    out.push_str("model_id,short_name,repo_slug,family,modality,arch_class,params_label,params_total_b,params_active_b,quantization,disk_gb,base_vram_gb,context_max_tokens,context_tested_tokens,precision_pct,hallucination_rate_pct,routerbench_index,zero_refusal_pass,hw_tier,gpu_sku,residency_mode,gpu_offload_pct,excluded_from_speed_ranking,peak_decode_tok_s,avg_decode_tok_s,peak_prefill_tok_s,license_spdx\n");

    for m in &bundle.models {
        let r = run_by_id.get(m.primary_run_id.as_str()).copied();
        let hw_tier = r.map(|x| x.hw_tier.as_str()).unwrap_or("");
        let gpu_sku = r.map(|x| x.gpu_sku.as_str()).unwrap_or("");
        let residency = r.map(|x| x.residency_mode.as_str()).unwrap_or("");
        let offload = r.map(|x| x.gpu_offload_pct).unwrap_or(0.0);
        let excluded = r.map(|x| x.excluded_from_speed_ranking).unwrap_or(false);
        let peak_dec = r.map(|x| x.peak_decode_tok_s).unwrap_or(0.0);
        let avg_dec = r.map(|x| x.avg_decode_tok_s).unwrap_or(0.0);
        let peak_pre = r.map(|x| x.peak_prefill_tok_s).unwrap_or(0.0);
        let rb_str = m
            .quality
            .routerbench_index
            .map(|v| format!("{v:.2}"))
            .unwrap_or_default();

        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{},{:.2},{:.2},{},{:.2},{:.2},{},{},{:.2},{:.2},{},{},{},{},{},{:.1},{},{:.2},{:.2},{:.2},{}",
            csv_cell(&m.model_id),
            csv_cell(&m.short_name),
            csv_cell(&m.repo_slug),
            csv_cell(&m.family),
            csv_cell(m.modality.as_str()),
            csv_cell(m.arch_class.as_str()),
            csv_cell(&m.params_label),
            m.params_total_b,
            m.params_active_b,
            csv_cell(&m.quantization),
            m.disk_gb,
            m.base_vram_gb,
            m.context_max_tokens,
            m.context_tested_tokens,
            m.quality.precision_pct,
            m.quality.hallucination_rate_pct,
            rb_str,
            m.quality.zero_refusal_pass,
            csv_cell(hw_tier),
            csv_cell(gpu_sku),
            csv_cell(residency),
            offload,
            excluded,
            peak_dec,
            avg_dec,
            peak_pre,
            csv_cell(&m.license_spdx)
        );
    }
    out
}

/// Formats a non-numeric CSV string cell with OWASP CWE-1236 formula-injection neutralization
/// (`=`, `+`, `-`, `@`, `\t`, `\r` prefixed with `'`) and RFC 4180 quoting.
pub fn csv_cell(val: &str) -> String {
    let sanitized: std::borrow::Cow<'_, str> = if matches!(
        val.as_bytes().first(),
        Some(b'=' | b'+' | b'-' | b'@' | b'\t' | b'\r')
    ) {
        std::borrow::Cow::Owned(format!("'{val}"))
    } else {
        std::borrow::Cow::Borrowed(val)
    };

    if sanitized.contains(',')
        || sanitized.contains('"')
        || sanitized.contains('\n')
        || sanitized.contains('\r')
    {
        format!("\"{}\"", sanitized.replace('"', "\"\""))
    } else {
        sanitized.into_owned()
    }
}
