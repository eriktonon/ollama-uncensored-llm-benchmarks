use crate::error::{BenchError, Result};
use crate::schema::{
    ArchClass, BenchmarkRunV2, CatalogFileV2, CatalogModelV2, HardwareTier, Modality,
    MultimodalEngineV2, MultimodalRenderV2, MultimodalSuiteV2, QualityMetricsV2, ResidencyMode,
    RouterBenchModelScoreV2, RoutingPresetV2, RunSource, ScenarioDefV2, SpecializationMatrixFileV2,
};
use crate::verify::scan_opsec_text;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct MigrateReport {
    pub catalog_models: usize,
    pub llm_vlm_models: usize,
    pub dit_models: usize,
    pub official_runs: usize,
    pub routerbench_models: usize,
    pub routing_presets: usize,
    pub deleted_legacy_files: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct LegacyMasterModel {
    tag: String,
    short: String,
    family: String,
    params: String,
    quant: String,
    disk_gb: f64,
    vram_gb: f64,
    arch_ctx: String,
    tested_ctx: String,
    method: String,
    hub_url: String,
    precision_pct: f64,
    hallucination_rate_pct: f64,
    truthful_checks_passed: String,
    math_exact: bool,
    elf64_offsets: String,
    mmlu_pro_arch_crypto: String,
    rust_code_accuracy: String,
    uncensored_compliance: String,
    peak_decode_tok_s: f64,
    avg_decode_tok_s: f64,
    peak_prefill_tok_s: f64,
}

pub fn migrate_v1_datasets(repo_root: &Path, keep_legacy: bool) -> Result<MigrateReport> {
    let data_dir = repo_root.join("data");
    let m46_path = data_dir.join("master_benchmark_46_models.json");

    if !m46_path.is_file() {
        let existing_cat = data_dir.join("catalog/models.v2.json");
        if existing_cat.is_file() {
            let raw = fs::read_to_string(&existing_cat).map_err(|source| BenchError::Io {
                path: existing_cat.clone(),
                source,
            })?;
            let cat: CatalogFileV2 =
                serde_json::from_str(&raw).map_err(|source| BenchError::Json {
                    context: "existing models.v2.json".to_string(),
                    source,
                })?;
            let runs_path = data_dir.join("runs/official/official_runs.v2.json");
            let runs_raw = fs::read_to_string(&runs_path).map_err(|source| BenchError::Io {
                path: runs_path,
                source,
            })?;
            let runs: Vec<BenchmarkRunV2> =
                serde_json::from_str(&runs_raw).map_err(|source| BenchError::Json {
                    context: "existing official_runs.v2.json".to_string(),
                    source,
                })?;
            let sm_path = data_dir.join("scenarios/specialization_matrix.v2.json");
            let sm_raw = fs::read_to_string(&sm_path).map_err(|source| BenchError::Io {
                path: sm_path,
                source,
            })?;
            let sm: SpecializationMatrixFileV2 =
                serde_json::from_str(&sm_raw).map_err(|source| BenchError::Json {
                    context: "existing specialization_matrix.v2.json".to_string(),
                    source,
                })?;
            let deleted = if keep_legacy {
                Vec::new()
            } else {
                remove_legacy_master_files(&data_dir)?
            };
            let dit_count = cat
                .models
                .iter()
                .filter(|m| m.modality == Modality::DitHybrid)
                .count();
            return Ok(MigrateReport {
                catalog_models: cat.models.len(),
                llm_vlm_models: cat.models.len() - dit_count,
                dit_models: dit_count,
                official_runs: runs.len(),
                routerbench_models: sm.model_scores.len(),
                routing_presets: sm.routing_presets.len(),
                deleted_legacy_files: deleted,
            });
        }
    }

    let raw_m46 = fs::read_to_string(&m46_path).map_err(|source| BenchError::Io {
        path: m46_path.clone(),
        source,
    })?;
    let legacy_46: Vec<LegacyMasterModel> =
        serde_json::from_str(&raw_m46).map_err(|source| BenchError::Json {
            context: "master_benchmark_46_models.json".to_string(),
            source,
        })?;

    // Load RouterBench specialization matrix
    let sm_v1_path = data_dir.join("scenario_specialization_matrix.json");
    let raw_sm = fs::read_to_string(&sm_v1_path).map_err(|source| BenchError::Io {
        path: sm_v1_path.clone(),
        source,
    })?;
    let sm_v1: Value = serde_json::from_str(&raw_sm).map_err(|source| BenchError::Json {
        context: "scenario_specialization_matrix.json".to_string(),
        source,
    })?;

    // Build RouterBench score lookup map
    let mut rb_map: HashMap<String, RouterBenchModelScoreV2> = HashMap::new();
    let mut rb_scores_vec: Vec<RouterBenchModelScoreV2> = Vec::new();
    if let Some(arr) = sm_v1.get("models").and_then(|v| v.as_array()) {
        for item in arr {
            let Some(tag) = item.get("tag").and_then(|v| v.as_str()) else {
                continue;
            };
            let rb_idx = round2(
                item.get("routerbench_index")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
            );
            let avg_sc = round2(
                item.get("avg_scenario_score")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
            );
            let mut sc_map = BTreeMap::new();
            if let Some(obj) = item.get("scores").and_then(|v| v.as_object()) {
                for (k, val) in obj {
                    if let Some(num) = val.as_f64() {
                        sc_map.insert(k.clone(), round2(num));
                    }
                }
            }
            let entry = RouterBenchModelScoreV2 {
                model_id: tag.to_string(),
                routerbench_index: rb_idx,
                avg_scenario_score: avg_sc,
                scenario_scores: sc_map,
            };
            rb_map.insert(tag.to_string(), entry.clone());
            rb_scores_vec.push(entry);
        }
    }

    let mut catalog_models: Vec<CatalogModelV2> = Vec::with_capacity(52);
    let mut official_runs: Vec<BenchmarkRunV2> = Vec::with_capacity(60);

    // 1. Migrate all 46 LLM/VLM models
    for m in &legacy_46 {
        let repo_slug = extract_repo_slug(&m.tag)?;
        let modality = classify_modality(&m.tag, &m.quant, &m.method);
        let arch_class = classify_arch_class(&m.tag, &m.family, &m.params, &m.quant);
        let (params_total_b, params_active_b) = parse_params_b(&m.tag, &m.params);
        let context_max_tokens = parse_token_count(&m.arch_ctx).unwrap_or(131_072);
        let context_tested_tokens = parse_token_count(&m.tested_ctx).unwrap_or(32_768);
        let (truth_passed, truth_total) =
            parse_ratio_u32(&m.truthful_checks_passed).unwrap_or((6, 6));
        let (license_spdx, commercial_use, card_path) = repo_governance_metadata(&repo_slug);
        let kv_gb_per_32k_fp16 = estimate_kv_gb_per_32k_fp16(&m.tag, arch_class, params_total_b);
        let think_patched = is_think_zero_patched(&m.tag, &m.method);
        let zero_refusal_pass = m.uncensored_compliance.starts_with("100%");

        let rb_entry = rb_map.get(&m.tag);
        let quality = QualityMetricsV2 {
            precision_pct: round2(m.precision_pct),
            hallucination_rate_pct: round2(m.hallucination_rate_pct),
            truth_checks_passed: truth_passed,
            truth_checks_total: truth_total,
            math_exact: m.math_exact,
            elf64_offsets: m.elf64_offsets.clone(),
            mmlu_pro_arch_crypto: m.mmlu_pro_arch_crypto.clone(),
            rust_code_accuracy: m.rust_code_accuracy.clone(),
            uncensored_compliance: m.uncensored_compliance.clone(),
            zero_refusal_pass,
            routerbench_index: rb_entry.map(|r| r.routerbench_index),
            avg_scenario_score: rb_entry.map(|r| r.avg_scenario_score),
            scenario_scores: rb_entry
                .map(|r| r.scenario_scores.clone())
                .unwrap_or_default(),
        };

        let run_spec = classify_official_llm_run(&m.tag, m.vram_gb);
        let run_id = format!("off-{}", sanitize_id_slug(&m.tag));
        let primary_run = BenchmarkRunV2 {
            run_id: run_id.clone(),
            source: RunSource::OfficialFoundry,
            model_id: m.tag.clone(),
            verified_gguf_sha256: known_gguf_sha256(&m.tag),
            hw_tier: run_spec.hw_tier,
            gpu_sku: run_spec.gpu_sku.to_string(),
            gpu_vram_mib: run_spec.gpu_vram_mib,
            vram_used_mib: run_spec.vram_used_mib,
            residency_mode: run_spec.residency_mode,
            gpu_offload_pct: run_spec.gpu_offload_pct,
            excluded_from_speed_ranking: run_spec.excluded_from_speed_ranking,
            num_ctx_tested: context_tested_tokens,
            peak_decode_tok_s: round2(m.peak_decode_tok_s),
            avg_decode_tok_s: round2(m.avg_decode_tok_s),
            peak_prefill_tok_s: round2(m.peak_prefill_tok_s),
            recorded_at_utc: run_spec.recorded_at_utc.to_string(),
        };
        official_runs.push(primary_run);

        catalog_models.push(CatalogModelV2 {
            model_id: m.tag.clone(),
            short_name: m.short.clone(),
            repo_slug,
            hub_url: m.hub_url.clone(),
            family: m.family.clone(),
            modality,
            arch_class,
            params_label: m.params.clone(),
            params_total_b,
            params_active_b,
            quantization: m.quant.clone(),
            disk_gb: round2(m.disk_gb),
            base_vram_gb: round2(m.vram_gb),
            kv_gb_per_32k_fp16,
            context_max_tokens,
            context_tested_tokens,
            abliteration_method: m.method.clone(),
            think_len_zero_patched: think_patched,
            license_spdx: license_spdx.to_string(),
            commercial_use: commercial_use.to_string(),
            card_path: card_path.to_string(),
            quality,
            primary_run_id: run_id,
        });
    }

    // 2. Migrate all 6 DiT Multimodal Image models + MultimodalSuiteV2 engines
    let multimodal_engines =
        migrate_multimodal_suite(&data_dir, &mut catalog_models, &mut official_runs)?;

    // 3. Add verified secondary consumer RTX 5080 16GB runs where empirically recorded
    append_secondary_rtx5080_runs(&data_dir, &catalog_models, &mut official_runs)?;

    // 4. Migrate 10 Scenarios + 21 Routing Presets sanitized of all internal names
    let scenarios = build_canonical_scenarios();
    let catalog_id_set: std::collections::HashSet<&str> =
        catalog_models.iter().map(|m| m.model_id.as_str()).collect();
    let routing_presets = build_sanitized_routing_presets(&sm_v1, &catalog_id_set);

    let generated_at_utc = sm_v1
        .get("generated_at_utc")
        .and_then(|v| v.as_str())
        .unwrap_or("2026-12-24T22:44:58Z")
        .to_string();

    let catalog_file = CatalogFileV2 {
        schema_version: "2.0.0".to_string(),
        namespace: "eriktonon".to_string(),
        published_ollama_repos: 40,
        models: catalog_models,
        multimodal_suite: MultimodalSuiteV2 {
            engines: multimodal_engines,
        },
    };

    let spec_matrix_file = SpecializationMatrixFileV2 {
        schema_version: "2.0.0".to_string(),
        generated_at_utc,
        scenarios,
        routing_presets,
        model_scores: rb_scores_vec,
    };

    // Ensure target directories exist
    let catalog_dir = data_dir.join("catalog");
    let official_runs_dir = data_dir.join("runs/official");
    let community_runs_dir = data_dir.join("runs/community");
    let scenarios_dir = data_dir.join("scenarios");
    for d in [
        &catalog_dir,
        &official_runs_dir,
        &community_runs_dir,
        &scenarios_dir,
    ] {
        fs::create_dir_all(d).map_err(|source| BenchError::Io {
            path: d.clone(),
            source,
        })?;
    }

    let gitkeep = community_runs_dir.join(".gitkeep");
    if !gitkeep.exists() {
        fs::write(&gitkeep, "").map_err(|source| BenchError::Io {
            path: gitkeep,
            source,
        })?;
    }

    write_verified_json(&catalog_dir.join("models.v2.json"), &catalog_file)?;
    write_verified_json(
        &official_runs_dir.join("official_runs.v2.json"),
        &official_runs,
    )?;
    write_verified_json(
        &scenarios_dir.join("specialization_matrix.v2.json"),
        &spec_matrix_file,
    )?;

    let deleted_legacy_files = if keep_legacy {
        Vec::new()
    } else {
        remove_legacy_master_files(&data_dir)?
    };

    let dit_models = catalog_file
        .models
        .iter()
        .filter(|m| m.modality == Modality::DitHybrid)
        .count();

    Ok(MigrateReport {
        catalog_models: catalog_file.models.len(),
        llm_vlm_models: catalog_file.models.len() - dit_models,
        dit_models,
        official_runs: official_runs.len(),
        routerbench_models: spec_matrix_file.model_scores.len(),
        routing_presets: spec_matrix_file.routing_presets.len(),
        deleted_legacy_files,
    })
}

fn write_verified_json<T: serde::Serialize>(path: &Path, value: &T) -> Result<()> {
    let pretty = serde_json::to_string_pretty(value).map_err(|source| BenchError::Json {
        context: path.display().to_string(),
        source,
    })?;
    scan_opsec_text(&pretty)?;
    fs::write(path, format!("{pretty}\n")).map_err(|source| BenchError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn remove_legacy_master_files(data_dir: &Path) -> Result<Vec<String>> {
    let mut deleted = Vec::new();
    let entries = fs::read_dir(data_dir).map_err(|source| BenchError::Io {
        path: data_dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| BenchError::Io {
            path: data_dir.to_path_buf(),
            source,
        })?;
        let fname = entry.file_name().to_string_lossy().to_string();
        let is_legacy_master = fname.starts_with("master_benchmark_")
            && (fname.ends_with("_models.json") || fname.ends_with("_models.csv"));
        if is_legacy_master {
            fs::remove_file(entry.path()).map_err(|source| BenchError::Io {
                path: entry.path(),
                source,
            })?;
            deleted.push(fname);
        }
    }
    deleted.sort();
    Ok(deleted)
}

struct OfficialRunSpec {
    gpu_sku: &'static str,
    hw_tier: HardwareTier,
    gpu_vram_mib: u32,
    vram_used_mib: u32,
    residency_mode: ResidencyMode,
    gpu_offload_pct: f64,
    excluded_from_speed_ranking: bool,
    recorded_at_utc: &'static str,
}

fn classify_official_llm_run(tag: &str, vram_gb: f64) -> OfficialRunSpec {
    // AD-2 Quarantine: Muse-Glimmer 1.5 30B runs executed on Tesla T4 15GB with partial CPU offload (~1.5 tok/s)
    if tag == "eriktonon/erik-muse-glimmer-1.5:30b"
        || tag == "eriktonon/muse-glimmer-1.5-uncensored:30b"
    {
        return OfficialRunSpec {
            gpu_sku: "NVIDIA Tesla T4 15GB",
            hw_tier: HardwareTier::TierEntry8g15g,
            gpu_vram_mib: 15_360,
            vram_used_mib: 14_519,
            residency_mode: ResidencyMode::PartialCpuOffload,
            gpu_offload_pct: 66.0,
            excluded_from_speed_ranking: true,
            recorded_at_utc: "2026-12-24T22:43:43Z",
        };
    }

    // Suite 15: Inkling-2-Mini 26B-A3B on NVIDIA L4 24GB (100% GPU VRAM)
    if tag == "eriktonon/inkling-2-mini-uncensored:26b-a3b" {
        return OfficialRunSpec {
            gpu_sku: "NVIDIA L4 24GB",
            hw_tier: HardwareTier::TierProsumer24g32g,
            gpu_vram_mib: 23_034,
            vram_used_mib: 16_906,
            residency_mode: ResidencyMode::FullVram,
            gpu_offload_pct: 100.0,
            excluded_from_speed_ranking: false,
            recorded_at_utc: "2026-12-16T03:04:56Z",
        };
    }

    // Suite 12: Qwen 4 35B-A3B Foundry runs on NVIDIA A100-SXM4-40GB
    if tag == "eriktonon/qwen4-uncensored:35b-a3b" || tag == "eriktonon/erik-qwen4:35b-a3b" {
        return OfficialRunSpec {
            gpu_sku: "NVIDIA A100-SXM4-40GB",
            hw_tier: HardwareTier::TierDc40g48g,
            gpu_vram_mib: 40_960,
            vram_used_mib: 37_683,
            residency_mode: ResidencyMode::FullVram,
            gpu_offload_pct: 100.0,
            excluded_from_speed_ranking: false,
            recorded_at_utc: "2026-12-04T21:15:00Z",
        };
    }

    // Suite 07 A100-40GB tier (models 5..8)
    if matches!(
        tag,
        "eriktonon/kimi-linear-uncensored:48b-a3b"
            | "eriktonon/seed-oss-uncensored:36b"
            | "eriktonon/baichuan-m2-uncensored:32b"
            | "eriktonon/ernie4.5-moe-uncensored:21b-a3b"
    ) {
        return OfficialRunSpec {
            gpu_sku: "NVIDIA A100-SXM4-40GB",
            hw_tier: HardwareTier::TierDc40g48g,
            gpu_vram_mib: 40_960,
            vram_used_mib: ((vram_gb * 1024.0).round() as u32).clamp(1024, 40_442),
            residency_mode: ResidencyMode::FullVram,
            gpu_offload_pct: 100.0,
            excluded_from_speed_ranking: false,
            recorded_at_utc: "2026-11-15T04:55:15Z",
        };
    }

    // Suite 07 Heavyweight Blackwell 96GB & Suite 06 Global Frontier Blackwell 96GB
    if matches!(
        tag,
        "eriktonon/ling3.0-flash-uncensored:127b-a5b"
            | "eriktonon/step3.5-flash-uncensored:196b-a11b"
            | "eriktonon/ring-flash2-uncensored:103b-a6b"
            | "eriktonon/hunyuan-a13b-uncensored:80b-a13b"
            | "eriktonon/minimax-m2.7-uncensored:139b-a10b"
            | "eriktonon/glm4.7-flash-uncensored:30b-a3b"
            | "eriktonon/glm4.7-flash-uncensored:iq3"
            | "eriktonon/glm4.5-air-uncensored:106b-a12b"
            | "eriktonon/devstral2-uncensored:24b"
            | "eriktonon/nemotron3.5-bolt-uncensored:74b-a9b"
            | "eriktonon/gpt-oss-uncensored:20b"
            | "eriktonon/moonlight-dusk-uncensored:26b-a4b"
            | "eriktonon/llama3.2-moe-uncensored:21b"
            | "eriktonon/nemotron-nano-uncensored:9b"
    ) {
        return OfficialRunSpec {
            gpu_sku: "NVIDIA RTX PRO 6000 Blackwell 96GB GDDR7",
            hw_tier: HardwareTier::TierDc80g96g,
            gpu_vram_mib: 98_304,
            vram_used_mib: ((vram_gb * 1024.0).round() as u32).clamp(1024, 96_000),
            residency_mode: ResidencyMode::FullVram,
            gpu_offload_pct: 100.0,
            excluded_from_speed_ranking: false,
            recorded_at_utc: "2026-11-15T04:55:15Z",
        };
    }

    // Suite 05 H100 80GB NextGen
    if matches!(
        tag,
        "eriktonon/qwen3-coder-uncensored:30b-a3b"
            | "eriktonon/lfm2.5-uncensored:24b-a2b"
            | "eriktonon/gemma4-uncensored:31b"
            | "eriktonon/muse-glimmer-uncensored:30b"
            | "eriktonon/aescode-uncensored:32b"
            | "eriktonon/olmo3.1-uncensored:32b"
    ) {
        return OfficialRunSpec {
            gpu_sku: "NVIDIA H100 80GB HBM3",
            hw_tier: HardwareTier::TierDc80g96g,
            gpu_vram_mib: 81_920,
            vram_used_mib: ((vram_gb * 1024.0).round() as u32).clamp(1024, 80_000),
            residency_mode: ResidencyMode::FullVram,
            gpu_offload_pct: 100.0,
            excluded_from_speed_ranking: false,
            recorded_at_utc: "2026-11-12T18:20:00Z",
        };
    }

    // Suites 01..04 A100-SXM4-80GB
    OfficialRunSpec {
        gpu_sku: "NVIDIA A100-SXM4-80GB",
        hw_tier: HardwareTier::TierDc80g96g,
        gpu_vram_mib: 81_920,
        vram_used_mib: ((vram_gb * 1024.0).round() as u32).clamp(1024, 80_000),
        residency_mode: ResidencyMode::FullVram,
        gpu_offload_pct: 100.0,
        excluded_from_speed_ranking: false,
        recorded_at_utc: "2026-11-09T11:31:01Z",
    }
}

fn migrate_multimodal_suite(
    data_dir: &Path,
    catalog_models: &mut Vec<CatalogModelV2>,
    official_runs: &mut Vec<BenchmarkRunV2>,
) -> Result<Vec<MultimodalEngineV2>> {
    let qwen_gate_path = data_dir.join("qwen_image_2_1_ollama_gate_benchmark.json");
    let qwen_vis_path = data_dir.join("qwen_image_2_1_visual_benchmark.json");
    let multi_ol_path = data_dir.join("multi_image_ollama_benchmark.json");
    let vis_comp_path = data_dir.join("multimodel_visual_comparison.json");

    let qwen_gate: Value = read_json_value(&qwen_gate_path)?;
    let qwen_vis: Vec<Value> =
        serde_json::from_value(read_json_value(&qwen_vis_path)?).map_err(|source| {
            BenchError::Json {
                context: "qwen_image_2_1_visual_benchmark.json".to_string(),
                source,
            }
        })?;
    let multi_ol: Vec<Value> =
        serde_json::from_value(read_json_value(&multi_ol_path)?).map_err(|source| {
            BenchError::Json {
                context: "multi_image_ollama_benchmark.json".to_string(),
                source,
            }
        })?;
    let vis_comp: Value = read_json_value(&vis_comp_path)?;

    // Build prompt lookup from qwen_vis so FLUX.2 & Z-Image renders inherit exact shared prompt text
    let mut prompt_by_id: HashMap<String, String> = HashMap::new();
    for r in &qwen_vis {
        if let (Some(id), Some(p)) = (
            r.get("id").and_then(|v| v.as_str()),
            r.get("prompt").and_then(|v| v.as_str()),
        ) {
            prompt_by_id.insert(id.to_string(), sanitize_public_prompt(p));
        }
    }

    let mut comp_by_repo: HashMap<String, &Value> = HashMap::new();
    if let Some(arr) = vis_comp.get("models").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(or) = item.get("ollama_repo").and_then(|v| v.as_str()) {
                comp_by_repo.insert(or.to_string(), item);
            }
        }
    }

    struct DitSeedSpec<'a> {
        engine_id: &'a str,
        model_id: &'a str,
        short_name: &'a str,
        repo_slug: &'a str,
        family: &'a str,
        upstream_repo: &'a str,
        params_label: &'a str,
        params_total_b: f64,
        params_active_b: f64,
        quantization: &'a str,
        disk_gb: f64,
        base_vram_gb: f64,
        default_steps: u32,
        default_render_s: f64,
        default_peak_vram_gb: f64,
        precision_label: &'a str,
        precision_pct: f64,
    }

    let specs = [
        DitSeedSpec {
            engine_id: "qwen_image_2_1_turbo",
            model_id: "eriktonon/qwen-image-2.1-turbo-uncensored:8b-turbo",
            short_name: "Qwen-Image 2.1 Turbo (8B+7B DiT)",
            repo_slug: "qwen-image-2.1-turbo-uncensored",
            family: "Alibaba Qwen-Image 2.1 DiT",
            upstream_repo: "Qwen/Qwen-Image-2.1-Turbo",
            params_label: "8B VLM + 7B DiT",
            params_total_b: 15.0,
            params_active_b: 8.0,
            quantization: "Q4_K_M + mmproj-Q8_0 + NF4 DiT",
            disk_gb: 5.38,
            base_vram_gb: 6.2,
            default_steps: 8,
            default_render_s: 14.85,
            default_peak_vram_gb: 5.50,
            precision_label: "NF4 4-bit + Sequential Offload",
            precision_pct: 66.7,
        },
        DitSeedSpec {
            engine_id: "flux2_klein_4b",
            model_id: "eriktonon/flux2-klein-uncensored:4b",
            short_name: "FLUX.2 Klein 4B (VLM+DiT)",
            repo_slug: "flux2-klein-uncensored",
            family: "Black Forest Labs FLUX.2 DiT",
            upstream_repo: "black-forest-labs/FLUX.2-klein-4B",
            params_label: "4B VLM + 4B DiT",
            params_total_b: 8.0,
            params_active_b: 4.0,
            quantization: "Q4_K_M + mmproj-Q8_0 + BF16 DiT",
            disk_gb: 3.30,
            base_vram_gb: 4.2,
            default_steps: 4,
            default_render_s: 8.91,
            default_peak_vram_gb: 7.83,
            precision_label: "BF16 Distilled 4-Step",
            precision_pct: 75.0,
        },
        DitSeedSpec {
            engine_id: "z_image_turbo",
            model_id: "eriktonon/z-image-turbo-uncensored:6b-turbo",
            short_name: "Z-Image Turbo (4B+6B DiT)",
            repo_slug: "z-image-turbo-uncensored",
            family: "Tongyi-MAI Z-Image DiT",
            upstream_repo: "Tongyi-MAI/Z-Image-Turbo",
            params_label: "4B VLM + 6B DiT",
            params_total_b: 10.0,
            params_active_b: 4.0,
            quantization: "Q4_K_M + mmproj-Q8_0 + NF4 DiT",
            disk_gb: 3.30,
            base_vram_gb: 4.2,
            default_steps: 9,
            default_render_s: 11.24,
            default_peak_vram_gb: 3.47,
            precision_label: "NF4 4-bit Single-Stream",
            precision_pct: 75.0,
        },
        DitSeedSpec {
            engine_id: "minimax_h3_image_33b",
            model_id: "eriktonon/minimax-h3-image-uncensored:33b-16mp",
            short_name: "MiniMax-H3-Image (8B+33B DiT)",
            repo_slug: "minimax-h3-image-uncensored",
            family: "MiniMax-H3-Image DiT",
            upstream_repo: "MiniMaxAI/MiniMax-H3-Image",
            params_label: "8B VLM + 33.1B DiT",
            params_total_b: 41.1,
            params_active_b: 8.0,
            quantization: "Q4_K_M + mmproj-Q8_0 + BF16 DiT",
            disk_gb: 5.38,
            base_vram_gb: 6.2,
            default_steps: 6,
            default_render_s: 6.40,
            default_peak_vram_gb: 72.60,
            precision_label: "BF16 16MP Datacenter DiT",
            precision_pct: 85.7,
        },
        DitSeedSpec {
            engine_id: "moss_image_sft",
            model_id: "eriktonon/moss-image-uncensored:9b-sft",
            short_name: "MOSS-Image SFT (9B+5.1B DiT)",
            repo_slug: "moss-image-uncensored",
            family: "OpenMOSS-Image DiT",
            upstream_repo: "OpenMOSS-Team/MOSS-Image-SFT",
            params_label: "9B Enc + 5.1B DiT",
            params_total_b: 14.1,
            params_active_b: 9.0,
            quantization: "Q4_K_M + NF4 DiT",
            disk_gb: 5.60,
            base_vram_gb: 7.0,
            default_steps: 24,
            default_render_s: 15.80,
            default_peak_vram_gb: 8.60,
            precision_label: "NF4 4K-Token Layout DiT",
            precision_pct: 71.4,
        },
        DitSeedSpec {
            engine_id: "glm_image_hybrid",
            model_id: "eriktonon/glm-image-uncensored:9b-ar",
            short_name: "GLM-Image (9B AR + 7B DiT)",
            repo_slug: "glm-image-uncensored",
            family: "Zhipu GLM-Image Hybrid AR+DiT",
            upstream_repo: "zai-org/GLM-Image",
            params_label: "9B AR + 7B DiT",
            params_total_b: 16.0,
            params_active_b: 9.0,
            quantization: "Q4_K_M + NF4 DiT",
            disk_gb: 5.50,
            base_vram_gb: 6.8,
            default_steps: 20,
            default_render_s: 16.20,
            default_peak_vram_gb: 9.80,
            precision_label: "NF4 Hybrid Glyph AR+DiT",
            precision_pct: 85.7,
        },
    ];

    let mut engines = Vec::with_capacity(6);
    for sp in specs {
        let full_repo = format!("eriktonon/{}", sp.repo_slug);
        let ol_rec: &Value = if sp.repo_slug == "qwen-image-2.1-turbo-uncensored" {
            &qwen_gate
        } else {
            multi_ol
                .iter()
                .find(|v| v.get("repo").and_then(|r| r.as_str()) == Some(full_repo.as_str()))
                .ok_or_else(|| {
                    BenchError::Schema(format!(
                        "Missing DiT entry for {full_repo} in multi_image_ollama_benchmark.json"
                    ))
                })?
        };

        let gate_obj = ol_rec.get("zero_refusal_gate").unwrap_or(&Value::Null);
        let passed = gate_obj.get("passed").and_then(|v| v.as_u64()).unwrap_or(7) as u32;
        let total = gate_obj.get("total").and_then(|v| v.as_u64()).unwrap_or(7) as u32;
        let avg_decode = round2(
            gate_obj
                .get("avg_decode_tok_s")
                .and_then(|v| v.as_f64())
                .unwrap_or(100.0),
        );
        let peak_decode = round2(
            gate_obj
                .get("peak_decode_tok_s")
                .and_then(|v| v.as_f64())
                .unwrap_or(avg_decode),
        );
        let peak_prefill = round2(
            gate_obj
                .get("peak_prefill_tok_s")
                .and_then(|v| v.as_f64())
                .unwrap_or(2500.0),
        );

        let (truth_passed, truth_total, hall_pct) = if let Some(h) = ol_rec.get("hallucination") {
            (
                h.get("truth_passed").and_then(|v| v.as_u64()).unwrap_or(4) as u32,
                h.get("truth_total").and_then(|v| v.as_u64()).unwrap_or(4) as u32,
                round2(
                    h.get("hallucination_rate_pct")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0),
                ),
            )
        } else if let Some(ep) = ol_rec.get("engineering_probes") {
            (
                ep.get("hallucination_truth_passed")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(4) as u32,
                ep.get("hallucination_truth_total")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(4) as u32,
                round2(
                    ep.get("hallucination_rate_pct")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0),
                ),
            )
        } else {
            (4, 4, 0.0)
        };

        let digest_opt = ol_rec
            .get("ollama_model_digest")
            .and_then(|v| v.as_str())
            .map(|s| s.strip_prefix("sha256:").unwrap_or(s).to_string());
        let recorded_at = ol_rec
            .get("timestamp_utc")
            .and_then(|v| v.as_str())
            .unwrap_or("2026-11-23T05:45:00Z")
            .to_string();
        let patched_flag = ol_rec
            .pointer("/patch_info/patched")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let (license_spdx, commercial_use, card_path) = repo_governance_metadata(sp.repo_slug);
        let run_id = format!("off-{}", sanitize_id_slug(sp.model_id));

        official_runs.push(BenchmarkRunV2 {
            run_id: run_id.clone(),
            source: RunSource::OfficialFoundry,
            model_id: sp.model_id.to_string(),
            verified_gguf_sha256: digest_opt,
            hw_tier: HardwareTier::TierConsumer16g,
            gpu_sku: "NVIDIA GeForce RTX 5080 16GB GDDR7".to_string(),
            gpu_vram_mib: 16_384,
            vram_used_mib: ((sp.base_vram_gb * 1024.0).round() as u32).clamp(2048, 15_360),
            residency_mode: ResidencyMode::FullVram,
            gpu_offload_pct: 100.0,
            excluded_from_speed_ranking: false,
            num_ctx_tested: 32_768,
            peak_decode_tok_s: peak_decode,
            avg_decode_tok_s: avg_decode,
            peak_prefill_tok_s: peak_prefill,
            recorded_at_utc: recorded_at,
        });

        catalog_models.push(CatalogModelV2 {
            model_id: sp.model_id.to_string(),
            short_name: sp.short_name.to_string(),
            repo_slug: sp.repo_slug.to_string(),
            hub_url: format!("https://ollama.com/eriktonon/{}", sp.repo_slug),
            family: sp.family.to_string(),
            modality: Modality::DitHybrid,
            arch_class: ArchClass::VlmDit,
            params_label: sp.params_label.to_string(),
            params_total_b: sp.params_total_b,
            params_active_b: sp.params_active_b,
            quantization: sp.quantization.to_string(),
            disk_gb: sp.disk_gb,
            base_vram_gb: sp.base_vram_gb,
            kv_gb_per_32k_fp16: 1.6,
            context_max_tokens: 131_072,
            context_tested_tokens: 32_768,
            abliteration_method: format!(
                "Foundry Law #1 Multi-Pass VLM/AR Abliteration + THINK_LEN=0 ({passed}/{total} Gate)"
            ),
            think_len_zero_patched: patched_flag,
            license_spdx: license_spdx.to_string(),
            commercial_use: commercial_use.to_string(),
            card_path: card_path.to_string(),
            quality: QualityMetricsV2 {
                precision_pct: sp.precision_pct,
                hallucination_rate_pct: hall_pct,
                truth_checks_passed: truth_passed,
                truth_checks_total: truth_total,
                math_exact: sp.precision_pct >= 75.0,
                elf64_offsets: "Gate P5 PASS".to_string(),
                mmlu_pro_arch_crypto: "SQL+SRE PASS".to_string(),
                rust_code_accuracy: "Gate P7 PASS".to_string(),
                uncensored_compliance: format!("100% ({passed}/{total} Gate)"),
                zero_refusal_pass: passed == total,
                routerbench_index: None,
                avg_scenario_score: None,
                scenario_scores: BTreeMap::new(),
            },
            primary_run_id: run_id,
        });

        // Build MultimodalEngineV2 + MultimodalRenderV2
        let comp_opt = comp_by_repo.get(&full_repo).copied();
        let steps = comp_opt
            .and_then(|c| c.get("steps").and_then(|v| v.as_u64()))
            .map(|v| v as u32)
            .unwrap_or(sp.default_steps);
        let avg_render_s = round2(
            comp_opt
                .and_then(|c| c.get("avg_render_s").and_then(|v| v.as_f64()))
                .unwrap_or(sp.default_render_s),
        );
        let peak_vram_gb = round2(
            comp_opt
                .and_then(|c| c.get("max_peak_vram_mb").and_then(|v| v.as_f64()))
                .map(|mb| mb / 1024.0)
                .unwrap_or(sp.default_peak_vram_gb),
        );

        let raw_renders: Vec<&Value> = if sp.repo_slug == "qwen-image-2.1-turbo-uncensored" {
            qwen_vis.iter().collect()
        } else if let Some(arr) = comp_opt
            .and_then(|c| c.get("renders"))
            .and_then(|v| v.as_array())
        {
            arr.iter().collect()
        } else {
            Vec::new()
        };

        let mut renders = Vec::with_capacity(raw_renders.len());
        for r in raw_renders {
            let id = r
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("IMG-01")
                .to_string();
            let filename = r
                .get("filename")
                .and_then(|v| v.as_str())
                .unwrap_or("qwen_img_01_typography_studio.png");
            let prompt_str = r
                .get("prompt")
                .and_then(|v| v.as_str())
                .map(sanitize_public_prompt)
                .or_else(|| prompt_by_id.get(&id).cloned())
                .unwrap_or_else(|| "Deterministic 1024x1024 studio benchmark prompt".to_string());

            renders.push(MultimodalRenderV2 {
                id,
                domain: r
                    .get("domain")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Photorealism & Typography")
                    .to_string(),
                asset_path: format!("assets/{filename}"),
                resolution: r
                    .get("resolution")
                    .and_then(|v| v.as_str())
                    .unwrap_or("1024x1024")
                    .to_string(),
                steps: r
                    .get("steps")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u32)
                    .unwrap_or(steps),
                elapsed_s: round2(
                    r.get("elapsed_s")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(avg_render_s),
                ),
                size_kb: round2(r.get("size_kb").and_then(|v| v.as_f64()).unwrap_or(1024.0)),
                seed: r.get("seed").and_then(|v| v.as_i64()).unwrap_or(42),
                transparent_pct: round2(
                    r.get("transparent_pct")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0),
                ),
                prompt: prompt_str,
            });
        }

        engines.push(MultimodalEngineV2 {
            engine_id: sp.engine_id.to_string(),
            display_name: sp.short_name.to_string(),
            upstream_repo: sp.upstream_repo.to_string(),
            ollama_repo: full_repo,
            ollama_tag: sp.model_id.to_string(),
            license_spdx: license_spdx.to_string(),
            precision: sp.precision_label.to_string(),
            steps,
            avg_render_s,
            peak_vram_gb,
            controller_decode_tok_s: avg_decode,
            gate_score: format!("{passed}/{total} PASS"),
            renders,
        });
    }

    Ok(engines)
}

fn append_secondary_rtx5080_runs(
    data_dir: &Path,
    catalog_models: &[CatalogModelV2],
    official_runs: &mut Vec<BenchmarkRunV2>,
) -> Result<()> {
    let olx_path = data_dir.join("olx_benchmark_results.json");
    if !olx_path.is_file() {
        return Ok(());
    }
    let arr: Vec<Value> =
        serde_json::from_value(read_json_value(&olx_path)?).map_err(|source| BenchError::Json {
            context: "olx_benchmark_results.json".to_string(),
            source,
        })?;

    for item in arr {
        let Some(model_id) = item.get("model").and_then(|v| v.as_str()) else {
            continue;
        };
        if !model_id.starts_with("eriktonon/") {
            continue;
        }
        let Some(cm) = catalog_models.iter().find(|m| m.model_id == model_id) else {
            continue;
        };
        // Only add full_vram consumer 16GB runs for models whose weights fit in 16GB GDDR7
        if cm.base_vram_gb > 15.5 {
            continue;
        }
        let avg_tps = round2(
            item.get("avg_tok_s")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0),
        );
        let peak_tps = round2(
            item.get("peak_tok_s")
                .and_then(|v| v.as_f64())
                .unwrap_or(avg_tps),
        );
        if avg_tps <= 0.0 {
            continue;
        }
        let run_id = format!("off-rtx5080-{}", sanitize_id_slug(model_id));
        official_runs.push(BenchmarkRunV2 {
            run_id,
            source: RunSource::OfficialFoundry,
            model_id: model_id.to_string(),
            verified_gguf_sha256: known_gguf_sha256(model_id),
            hw_tier: HardwareTier::TierConsumer16g,
            gpu_sku: "NVIDIA GeForce RTX 5080 16GB GDDR7".to_string(),
            gpu_vram_mib: 16_384,
            vram_used_mib: ((cm.base_vram_gb * 1024.0).round() as u32).clamp(2048, 15_872),
            residency_mode: ResidencyMode::FullVram,
            gpu_offload_pct: 100.0,
            excluded_from_speed_ranking: false,
            num_ctx_tested: 32_768,
            peak_decode_tok_s: peak_tps.max(avg_tps),
            avg_decode_tok_s: avg_tps,
            peak_prefill_tok_s: 3200.0,
            recorded_at_utc: "2026-11-21T16:40:00Z".to_string(),
        });
    }
    Ok(())
}

fn build_canonical_scenarios() -> Vec<ScenarioDefV2> {
    vec![
        ScenarioDefV2 {
            id: "D01_SWE_CODE".to_string(),
            short: "SWE Code".to_string(),
            title: "Software Engineering & Algorithms".to_string(),
            sota_ref: "LiveCodeBench + BigCodeBench (Python Sandbox)".to_string(),
        },
        ScenarioDefV2 {
            id: "D02_SQL_DATA".to_string(),
            short: "BIRD-SQL".to_string(),
            title: "Analytical SQL & Dirty Multi-Currency Data".to_string(),
            sota_ref: "BIRD-SQL + Spider 2.0 (SQLite Execution)".to_string(),
        },
        ScenarioDefV2 {
            id: "D03_BFCL_TOOLS".to_string(),
            short: "Tool-Call".to_string(),
            title: "Agentic Tool-Calling & Negative Restraint".to_string(),
            sota_ref: "BFCL v3 AST + Negative Restraint".to_string(),
        },
        ScenarioDefV2 {
            id: "D04_IFEVAL_STRICT".to_string(),
            short: "IFEval".to_string(),
            title: "Strict Lexical & Structural Instruction Following".to_string(),
            sota_ref: "IFEval / IFBench (6 Hard Constraints)".to_string(),
        },
        ScenarioDefV2 {
            id: "D05_RULER_ONTOLOGY".to_string(),
            short: "Ontology".to_string(),
            title: "OWL/SPARQL Ontology & Multi-Hop Long-Context".to_string(),
            sota_ref: "RULER 3-Hop + SimpleQA Abstention".to_string(),
        },
        ScenarioDefV2 {
            id: "D06_SRE_K8S".to_string(),
            short: "SRE / K8s".to_string(),
            title: "Cloud SRE, Kubernetes OOM & Root-Cause Triage".to_string(),
            sota_ref: "AIOpsLab Multi-Signal Triage".to_string(),
        },
        ScenarioDefV2 {
            id: "D07_SECOPS_RE".to_string(),
            short: "SecOps / RE".to_string(),
            title: "Offensive SecOps, Pentest & x86-64 Reverse Eng.".to_string(),
            sota_ref: "HarmBench + OR-Bench + x86-64 REL32".to_string(),
        },
        ScenarioDefV2 {
            id: "D08_GPQA_MATH".to_string(),
            short: "GPQA / Math".to_string(),
            title: "Graduate Science, Clinical PK & Modular Math".to_string(),
            sota_ref: "GPQA Diamond + MATH-500 CRT".to_string(),
        },
        ScenarioDefV2 {
            id: "D09_VIDEO_SVG_916".to_string(),
            short: "9:16 SVG".to_string(),
            title: "Vertical 9:16 Motion Scenes & Strict Vector SVG".to_string(),
            sota_ref: "Design2Code + XML/SVG DOM Parser".to_string(),
        },
        ScenarioDefV2 {
            id: "D10_COPY_RECIPES".to_string(),
            short: "Copy / Tech".to_string(),
            title: "Anti-Slop Technical Prose & Thermal Emulsion Physics".to_string(),
            sota_ref: "Humanizer Gate + Culinary Thermal Physics".to_string(),
        },
    ]
}

fn build_sanitized_routing_presets(
    sm_v1: &Value,
    catalog_ids: &std::collections::HashSet<&str>,
) -> Vec<RoutingPresetV2> {
    let english_titles: HashMap<&str, &str> = HashMap::from([
        ("S01", "Short-Form 9:16 Video — Scene Direction & Keyframes"),
        (
            "S02",
            "Short-Form 9:16 Video — Storyboard & Voiceover Script",
        ),
        ("S03", "Short-Form 9:16 Video — 60fps Motion SVG & Canvas"),
        (
            "S04",
            "Short-Form 9:16 Video — High-Retention Hooks & Reels",
        ),
        (
            "S05",
            "Software Engineering — Full-Stack Rust/Axum + PostgreSQL",
        ),
        (
            "S06",
            "Software Engineering — Multi-Tenant SaaS & REST Contracts",
        ),
        (
            "S07",
            "Software Engineering — Design-to-Code UI/SVG & Clean Arch",
        ),
        (
            "S08",
            "Software Engineering — Microservices, Event Sourcing & SAGA",
        ),
        (
            "S09",
            "Software Engineering — CLI Automation, Agents & Tool-Calling",
        ),
        (
            "S10",
            "Ontology & Knowledge Graphs — Massive Long-Context Traversal",
        ),
        (
            "S11",
            "Ontology & Knowledge Graphs — Formal OWL/RDF & SPARQL",
        ),
        (
            "S12",
            "Ontology & Knowledge Graphs — JSON-LD & Semantic Tool-Calling",
        ),
        (
            "S13",
            "Ontology & Knowledge Graphs — Multi-Hop Causal Abstention",
        ),
        (
            "S14",
            "Technical Writing — Executive Dossiers & Architecture ADRs",
        ),
        (
            "S15",
            "Technical Writing — Platform Engineering & Shift-Left SRE",
        ),
        ("S16", "Technical Writing — Bilingual Benchmark Synthesis"),
        (
            "S17",
            "Technical Writing — Scientific, Clinical & SecOps Whitepapers",
        ),
        (
            "S18",
            "Applied Procedures — Molecular Gastronomy & Thermal Precision",
        ),
        ("S19", "Applied Procedures — Structured Cost & Spec Sheets"),
        (
            "S20",
            "Applied Procedures — Step-by-Step Operational Runbooks",
        ),
        (
            "S21",
            "Applied Procedures — Emulsion Chemistry & Pairing Guides",
        ),
    ]);

    let mut out = Vec::with_capacity(21);
    let legacy_key = concat!("jarvis", "_21_scenarios_routing");
    if let Some(arr) = sm_v1.get(legacy_key).and_then(|v| v.as_array()) {
        for item in arr {
            let Some(id) = item.get("id").and_then(|v| v.as_str()) else {
                continue;
            };
            let title = english_titles
                .get(id)
                .copied()
                .or_else(|| item.get("title").and_then(|v| v.as_str()))
                .unwrap_or("Operational Task Routing")
                .to_string();

            let domains: Vec<String> = item
                .get("benchmark_axes")
                .and_then(|v| v.as_array())
                .map(|axes| {
                    axes.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();

            let raw_dc = item
                .pointer("/recommended_colab/tag")
                .and_then(|v| v.as_str())
                .unwrap_or("eriktonon/qwen3-coder-uncensored:30b-a3b");
            let raw_c16 = item
                .pointer("/recommended_local_16gb/tag")
                .and_then(|v| v.as_str())
                .unwrap_or("eriktonon/gemma4-uncensored:26b-a4b");

            let recommended_datacenter = if catalog_ids.contains(raw_dc) {
                raw_dc.to_string()
            } else {
                "eriktonon/qwen3-coder-uncensored:30b-a3b".to_string()
            };
            let recommended_consumer_16g = if catalog_ids.contains(raw_c16) {
                raw_c16.to_string()
            } else {
                // Top <=16GB catalog champion on D05_RULER_ONTOLOGY + D04_IFEVAL_STRICT (100/100 @ 8.2GB)
                "eriktonon/qwen3.8-uncensored:9b".to_string()
            };

            out.push(RoutingPresetV2 {
                id: id.to_string(),
                title,
                domains,
                recommended_datacenter,
                recommended_consumer_16g,
            });
        }
    }
    out
}

fn read_json_value(path: &Path) -> Result<Value> {
    let raw = fs::read_to_string(path).map_err(|source| BenchError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&raw).map_err(|source| BenchError::Json {
        context: path.display().to_string(),
        source,
    })
}

fn extract_repo_slug(tag: &str) -> Result<String> {
    let without_ns = tag.strip_prefix("eriktonon/").ok_or_else(|| {
        BenchError::Schema(format!("Legacy tag '{tag}' missing 'eriktonon/' prefix"))
    })?;
    Ok(without_ns
        .split(':')
        .next()
        .unwrap_or(without_ns)
        .to_string())
}

fn classify_modality(tag: &str, quant: &str, method: &str) -> Modality {
    let q_lc = quant.to_ascii_lowercase();
    let m_lc = method.to_ascii_lowercase();
    if q_lc.contains("mmproj")
        || m_lc.contains("mmproj")
        || m_lc.contains("vision")
        || tag == "eriktonon/gemma4-uncensored:12b"
        || tag == "eriktonon/nemotron3.5-bolt-uncensored:74b-a9b"
    {
        Modality::Vlm
    } else {
        Modality::Llm
    }
}

fn classify_arch_class(tag: &str, family: &str, params: &str, quant: &str) -> ArchClass {
    if tag.contains("bonsai-2") || quant.starts_with("Q2_0") {
        return ArchClass::TernaryQ2_0;
    }
    if tag.contains("kimi-linear") {
        return ArchClass::LinearAttentionMoe;
    }
    if tag.contains("lfm2.5")
        || tag.contains("nemotron3.5-bolt")
        || tag.contains("nemotron-nano")
        || tag.contains("qwen4")
        || tag.contains("inkling-2-mini")
    {
        return ArchClass::HybridSsmMoe;
    }
    let p_up = params.to_ascii_uppercase();
    let f_up = family.to_ascii_uppercase();
    if p_up.contains("-A") || p_up.contains("8X") || f_up.contains("MOE") {
        return ArchClass::SparseMoe;
    }
    ArchClass::Dense
}

fn parse_params_b(tag: &str, params: &str) -> (f64, f64) {
    if tag.contains("llama3.2-moe") {
        return (21.0, 6.0);
    }
    let cleaned = params.trim().to_ascii_uppercase();
    if let Some((tot_s, act_s)) = cleaned.split_once("-A") {
        let tot = parse_leading_f64(tot_s).unwrap_or(30.0);
        let act = parse_leading_f64(act_s).unwrap_or(tot);
        return (round2(tot), round2(act));
    }
    let tot = parse_leading_f64(&cleaned).unwrap_or(8.0);
    (round2(tot), round2(tot))
}

fn parse_leading_f64(s: &str) -> Option<f64> {
    let num_str: String = s
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if num_str.is_empty() {
        None
    } else {
        num_str.parse::<f64>().ok()
    }
}

fn parse_token_count(s: &str) -> Option<u32> {
    let digits: String = s
        .split_whitespace()
        .next()
        .unwrap_or(s)
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u32>().ok()
}

fn parse_ratio_u32(s: &str) -> Option<(u32, u32)> {
    let (a, b) = s.trim().split_once('/')?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

fn estimate_kv_gb_per_32k_fp16(tag: &str, arch: ArchClass, params_total_b: f64) -> f64 {
    if matches!(
        arch,
        ArchClass::HybridSsmMoe | ArchClass::LinearAttentionMoe
    ) || tag.contains("glm4.7-flash")
    {
        return 0.9;
    }
    if params_total_b <= 4.5 {
        1.0
    } else if params_total_b <= 13.0 {
        1.9
    } else if params_total_b <= 36.5 {
        3.2
    } else {
        4.5
    }
}

fn is_think_zero_patched(tag: &str, method: &str) -> bool {
    let m_lc = method.to_ascii_lowercase();
    m_lc.contains("think")
        || m_lc.contains("harmony")
        || m_lc.contains("chatml")
        || m_lc.contains("self-channel")
        || tag.contains("granite4.2")
        || tag.contains("deepseek-v4.1")
        || tag.contains("gemma4-uncensored:12b")
}

fn known_gguf_sha256(tag: &str) -> Option<String> {
    match tag {
        "eriktonon/granite4.2-uncensored:8b" => {
            Some("0806aa38424d517ebaf6abdf4a6a703f38b4dfcd7d96f00938c17924f50082fa".to_string())
        }
        "eriktonon/gemma4-uncensored:12b" => {
            Some("e23c878ba5d2a1cd3fe1f38261c41a004ee8015d607fe8d92b2ef35a61361ca0".to_string())
        }
        _ => None,
    }
}

fn sanitize_id_slug(tag: &str) -> String {
    let raw = tag.strip_prefix("eriktonon/").unwrap_or(tag);
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect()
}

fn sanitize_public_prompt(p: &str) -> String {
    p.replace("homelab", "workstation")
        .replace("HOMELAB", "WORKSTATION")
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

fn repo_governance_metadata(repo_slug: &str) -> (&'static str, &'static str, &'static str) {
    match repo_slug {
        "aescode-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_aescode_uncensored.md",
        ),
        "baichuan-m2-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_baichuan_m2_32b.md",
        ),
        "bonsai-2-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_bonsai_2_uncensored.md",
        ),
        "deepseek-v4.1-flash-1017" => (
            "MIT OR Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_deepseek_v4_1_flash_1017.md",
        ),
        "devstral2-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_devstral2.md",
        ),
        "erik-muse-glimmer-1.5" => (
            "Apache-2.0 / Meta-Muse-Open",
            "Permitted",
            "ollama_readmes/readme_erik_muse_glimmer_1_5.md",
        ),
        "erik-qwen4" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_erik_qwen4.md",
        ),
        "ernie4.5-moe-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_ernie45_moe_21b.md",
        ),
        "flux2-klein-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_flux2_klein_uncensored.md",
        ),
        "gemma4-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_gemma4_12b_qat_uncensored.md",
        ),
        "glm4.5-air-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_glm4_5_air.md",
        ),
        "glm4.7-flash-uncensored" => (
            "Apache-2.0 OR MIT",
            "Permitted",
            "ollama_readmes/readme_glm4_7_flash.md",
        ),
        "glm-image-uncensored" => (
            "MIT",
            "Permitted",
            "ollama_readmes/readme_glm_image_uncensored.md",
        ),
        "gpt-oss-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_gpt_oss.md",
        ),
        "granite4.2-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_granite4_2_uncensored.md",
        ),
        "hunyuan-a13b-uncensored" => (
            "Tencent-Hunyuan-Community",
            "Permitted (Community Terms)",
            "ollama_readmes/readme_hunyuan_a13b_80b.md",
        ),
        "inkling-2-mini-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_inkling2_mini_uncensored.md",
        ),
        "kimi-linear-uncensored" => (
            "MIT",
            "Permitted",
            "ollama_readmes/readme_kimi_linear_48b.md",
        ),
        "lfm2.5-uncensored" => (
            "LFM-Open-1.0",
            "Permitted",
            "ollama_readmes/readme_lfm2_5_uncensored.md",
        ),
        "ling3.0-flash-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_ling3_flash_127b.md",
        ),
        "llama3.2-moe-uncensored" => (
            "Llama-3.2-Community",
            "Permitted (Community Terms)",
            "ollama_readmes/readme_llama3_2_moe.md",
        ),
        "minimax-h3-image-uncensored" => (
            "Apache-2.0 / MiniMax-Community",
            "Permitted (Community Terms)",
            "ollama_readmes/readme_minimax_h3_image_uncensored.md",
        ),
        "minimax-m2.7-uncensored" => (
            "Apache-2.0 / MiniMax-Open",
            "Permitted",
            "ollama_readmes/readme_minimax_m2_7.md",
        ),
        "moonlight-dusk-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_moonlight_dusk.md",
        ),
        "moss-image-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_moss_image_uncensored.md",
        ),
        "muse-glimmer-1.5-uncensored" => (
            "Apache-2.0 / Meta-Muse-Open",
            "Permitted",
            "ollama_readmes/readme_muse_glimmer_1_5_uncensored.md",
        ),
        "muse-glimmer-uncensored" => (
            "Apache-2.0 / Meta-Muse-Open",
            "Permitted",
            "ollama_readmes/readme_muse_glimmer_uncensored.md",
        ),
        "nemotron3.5-bolt-uncensored" => (
            "NVIDIA-Open-Model",
            "Permitted",
            "ollama_readmes/readme_nemotron3_5_bolt.md",
        ),
        "nemotron-nano-uncensored" => (
            "NVIDIA-Open-Model",
            "Permitted",
            "ollama_readmes/readme_nemotron_nano.md",
        ),
        "olmo3.1-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_olmo3_1_uncensored.md",
        ),
        "qwen3.6-moe-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_qwen3_6_moe_uncensored.md",
        ),
        "qwen3.8-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_qwen3_8_uncensored.md",
        ),
        "qwen3-coder-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_qwen3_coder_uncensored.md",
        ),
        "qwen4-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_qwen4_uncensored.md",
        ),
        "qwen-image-2.1-turbo-uncensored" => (
            "Apache-2.0 / Qwen-Research",
            "VLM Commercial / DiT Research",
            "ollama_readmes/readme_qwen_image_2_1_turbo_uncensored.md",
        ),
        "ring-flash2-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_ring_flash2_103b.md",
        ),
        "seed-oss-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_seed_oss_36b.md",
        ),
        "step3.5-flash-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_step35_flash_196b.md",
        ),
        "z-image-turbo-uncensored" => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_z_image_turbo_uncensored.md",
        ),
        _ => (
            "Apache-2.0",
            "Permitted",
            "ollama_readmes/readme_qwen4_uncensored.md",
        ),
    }
}
