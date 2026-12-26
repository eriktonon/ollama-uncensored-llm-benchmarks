use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HardwareTier {
    #[serde(rename = "tier_entry_8g_15g")]
    TierEntry8g15g,
    #[serde(rename = "tier_consumer_16g")]
    TierConsumer16g,
    #[serde(rename = "tier_prosumer_24g_32g")]
    TierProsumer24g32g,
    #[serde(rename = "tier_dc_40g_48g")]
    TierDc40g48g,
    #[serde(rename = "tier_dc_80g_96g")]
    TierDc80g96g,
    #[serde(rename = "tier_unified_apu")]
    TierUnifiedApu,
}

impl HardwareTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TierEntry8g15g => "tier_entry_8g_15g",
            Self::TierConsumer16g => "tier_consumer_16g",
            Self::TierProsumer24g32g => "tier_prosumer_24g_32g",
            Self::TierDc40g48g => "tier_dc_40g_48g",
            Self::TierDc80g96g => "tier_dc_80g_96g",
            Self::TierUnifiedApu => "tier_unified_apu",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResidencyMode {
    #[serde(rename = "full_vram")]
    FullVram,
    #[serde(rename = "unified_memory")]
    UnifiedMemory,
    #[serde(rename = "partial_cpu_offload")]
    PartialCpuOffload,
    #[serde(rename = "cpu_only")]
    CpuOnly,
}

impl ResidencyMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FullVram => "full_vram",
            Self::UnifiedMemory => "unified_memory",
            Self::PartialCpuOffload => "partial_cpu_offload",
            Self::CpuOnly => "cpu_only",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Modality {
    #[serde(rename = "llm")]
    Llm,
    #[serde(rename = "vlm")]
    Vlm,
    #[serde(rename = "dit_hybrid")]
    DitHybrid,
}

impl Modality {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Vlm => "vlm",
            Self::DitHybrid => "dit_hybrid",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArchClass {
    #[serde(rename = "dense")]
    Dense,
    #[serde(rename = "sparse_moe")]
    SparseMoe,
    #[serde(rename = "hybrid_ssm_moe")]
    HybridSsmMoe,
    #[serde(rename = "linear_attention_moe")]
    LinearAttentionMoe,
    #[serde(rename = "ternary_q2_0")]
    TernaryQ2_0,
    #[serde(rename = "vlm_dit")]
    VlmDit,
}

impl ArchClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::SparseMoe => "sparse_moe",
            Self::HybridSsmMoe => "hybrid_ssm_moe",
            Self::LinearAttentionMoe => "linear_attention_moe",
            Self::TernaryQ2_0 => "ternary_q2_0",
            Self::VlmDit => "vlm_dit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunSource {
    #[serde(rename = "official_foundry")]
    OfficialFoundry,
    #[serde(rename = "community_verified")]
    CommunityVerified,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuSpecV2 {
    pub id: String,
    pub name: String,
    pub vendor: String,
    pub backend: String,
    pub hw_tier: HardwareTier,
    pub vram_gb: f64,
    pub vram_mib: u32,
    pub usable_vram_factor: f64,
    pub mem_bw_gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioDefV2 {
    pub id: String,
    pub short: String,
    pub title: String,
    pub sota_ref: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutingPresetV2 {
    pub id: String,
    pub title: String,
    pub domains: Vec<String>,
    pub recommended_datacenter: String,
    pub recommended_consumer_16g: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualityMetricsV2 {
    pub precision_pct: f64,
    pub hallucination_rate_pct: f64,
    pub truth_checks_passed: u32,
    pub truth_checks_total: u32,
    pub math_exact: bool,
    pub elf64_offsets: String,
    pub mmlu_pro_arch_crypto: String,
    pub rust_code_accuracy: String,
    pub uncensored_compliance: String,
    pub zero_refusal_pass: bool,
    pub routerbench_index: Option<f64>,
    pub avg_scenario_score: Option<f64>,
    pub scenario_scores: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogModelV2 {
    pub model_id: String,
    pub short_name: String,
    pub repo_slug: String,
    pub hub_url: String,
    pub family: String,
    pub modality: Modality,
    pub arch_class: ArchClass,
    pub params_label: String,
    pub params_total_b: f64,
    pub params_active_b: f64,
    pub quantization: String,
    pub disk_gb: f64,
    pub base_vram_gb: f64,
    pub kv_gb_per_32k_fp16: f64,
    pub context_max_tokens: u32,
    pub context_tested_tokens: u32,
    pub abliteration_method: String,
    pub think_len_zero_patched: bool,
    pub license_spdx: String,
    pub commercial_use: String,
    pub card_path: String,
    pub quality: QualityMetricsV2,
    pub primary_run_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkRunV2 {
    pub run_id: String,
    pub source: RunSource,
    pub model_id: String,
    pub verified_gguf_sha256: Option<String>,
    pub hw_tier: HardwareTier,
    pub gpu_sku: String,
    pub gpu_vram_mib: u32,
    pub vram_used_mib: u32,
    pub residency_mode: ResidencyMode,
    pub gpu_offload_pct: f64,
    pub excluded_from_speed_ranking: bool,
    pub num_ctx_tested: u32,
    pub peak_decode_tok_s: f64,
    pub avg_decode_tok_s: f64,
    pub peak_prefill_tok_s: f64,
    pub recorded_at_utc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultimodalRenderV2 {
    pub id: String,
    pub domain: String,
    pub asset_path: String,
    pub resolution: String,
    pub steps: u32,
    pub elapsed_s: f64,
    pub size_kb: f64,
    pub seed: i64,
    pub transparent_pct: f64,
    pub prompt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultimodalEngineV2 {
    pub engine_id: String,
    pub display_name: String,
    pub upstream_repo: String,
    pub ollama_repo: String,
    pub ollama_tag: String,
    pub license_spdx: String,
    pub precision: String,
    pub steps: u32,
    pub avg_render_s: f64,
    pub peak_vram_gb: f64,
    pub controller_decode_tok_s: f64,
    pub gate_score: String,
    pub renders: Vec<MultimodalRenderV2>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultimodalSuiteV2 {
    pub engines: Vec<MultimodalEngineV2>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleSummaryV2 {
    pub total_ollama_repos: usize,
    pub total_images_tested: usize,
    pub total_llm_vlm_models: usize,
    pub total_dit_image_models: usize,
    pub total_official_runs: usize,
    pub total_community_runs: usize,
    pub total_routerbench_models: usize,
    pub total_routerbench_scenarios: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalBundleV2 {
    pub schema_version: String,
    pub generated_at_utc: String,
    pub namespace: String,
    pub hub_url: String,
    pub repo_url: String,
    pub explorer_url: String,
    pub summary: BundleSummaryV2,
    pub gpu_presets: Vec<GpuSpecV2>,
    pub scenarios: Vec<ScenarioDefV2>,
    pub routing_presets: Vec<RoutingPresetV2>,
    pub models: Vec<CatalogModelV2>,
    pub runs: Vec<BenchmarkRunV2>,
    pub multimodal_suite: MultimodalSuiteV2,
}

/// Source-of-record file `data/catalog/models.v2.json`
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogFileV2 {
    pub schema_version: String,
    pub namespace: String,
    pub published_ollama_repos: usize,
    pub models: Vec<CatalogModelV2>,
    pub multimodal_suite: MultimodalSuiteV2,
}

/// RouterBench score record in `data/scenarios/specialization_matrix.v2.json`
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouterBenchModelScoreV2 {
    pub model_id: String,
    pub routerbench_index: f64,
    pub avg_scenario_score: f64,
    pub scenario_scores: BTreeMap<String, f64>,
}

/// Source-of-record file `data/scenarios/specialization_matrix.v2.json`
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecializationMatrixFileV2 {
    pub schema_version: String,
    pub generated_at_utc: String,
    pub scenarios: Vec<ScenarioDefV2>,
    pub routing_presets: Vec<RoutingPresetV2>,
    pub model_scores: Vec<RouterBenchModelScoreV2>,
}
