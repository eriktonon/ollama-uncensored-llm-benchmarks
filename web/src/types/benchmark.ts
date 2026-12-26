export type HardwareTier =
  | 'tier_entry_8g_15g'
  | 'tier_consumer_16g'
  | 'tier_prosumer_24g_32g'
  | 'tier_dc_40g_48g'
  | 'tier_dc_80g_96g'
  | 'tier_unified_apu';

export type ResidencyMode =
  | 'full_vram'
  | 'unified_memory'
  | 'partial_cpu_offload'
  | 'cpu_only';

export type Modality = 'llm' | 'vlm' | 'dit_hybrid';

export type ArchClass =
  | 'dense'
  | 'sparse_moe'
  | 'hybrid_ssm_moe'
  | 'linear_attention_moe'
  | 'ternary_q2_0'
  | 'vlm_dit';

export interface GpuSpecV2 {
  id: string;
  name: string;
  vendor: 'nvidia' | 'apple' | 'amd';
  backend: 'cuda' | 'metal' | 'rocm';
  hw_tier: HardwareTier;
  vram_gb: number;
  vram_mib: number;
  usable_vram_factor: number; // 0.92 discrete, 0.75 Apple Metal default
  mem_bw_gbps: number;
}

export interface ScenarioDefV2 {
  id: string; // e.g. "D01_SWE_CODE"
  short: string; // e.g. "SWE Code"
  title: string;
  sota_ref: string;
}

export interface RoutingPresetV2 {
  id: string; // e.g. "S01"
  title: string;
  domains: string[]; // subset of D01..D10
  recommended_datacenter: string;
  recommended_consumer_16g: string;
}

export interface QualityMetricsV2 {
  precision_pct: number;
  hallucination_rate_pct: number;
  truth_checks_passed: number;
  truth_checks_total: number;
  math_exact: boolean;
  elf64_offsets: string;
  mmlu_pro_arch_crypto: string;
  rust_code_accuracy: string;
  uncensored_compliance: string;
  zero_refusal_pass: boolean;
  routerbench_index: number | null;
  avg_scenario_score: number | null;
  scenario_scores: Record<string, number>;
}

export interface CatalogModelV2 {
  model_id: string;
  short_name: string;
  repo_slug: string;
  hub_url: string;
  family: string;
  modality: Modality;
  arch_class: ArchClass;
  params_label: string;
  params_total_b: number;
  params_active_b: number;
  quantization: string;
  disk_gb: number;
  base_vram_gb: number;
  kv_gb_per_32k_fp16: number;
  context_max_tokens: number;
  context_tested_tokens: number;
  abliteration_method: string;
  think_len_zero_patched: boolean;
  license_spdx: string;
  commercial_use: string;
  card_path: string;
  quality: QualityMetricsV2;
  primary_run_id: string;
}

export interface BenchmarkRunV2 {
  run_id: string;
  source: 'official_foundry' | 'community_verified';
  model_id: string;
  verified_gguf_sha256: string | null;
  hw_tier: HardwareTier;
  gpu_sku: string;
  gpu_vram_mib: number;
  vram_used_mib: number;
  residency_mode: ResidencyMode;
  gpu_offload_pct: number;
  excluded_from_speed_ranking: boolean;
  num_ctx_tested: number;
  peak_decode_tok_s: number;
  avg_decode_tok_s: number;
  peak_prefill_tok_s: number;
  recorded_at_utc: string;
}

export interface MultimodalRenderV2 {
  id: string; // "IMG-01" .. "IMG-06"
  domain: string;
  asset_path: string; // e.g. "assets/qwen_img_01_typography_studio.png"
  resolution: string;
  steps: number;
  elapsed_s: number;
  size_kb: number;
  seed: number;
  transparent_pct: number;
  prompt: string;
}

export interface MultimodalEngineV2 {
  engine_id: string;
  display_name: string;
  upstream_repo: string;
  ollama_repo: string;
  ollama_tag: string;
  license_spdx: string;
  precision: string;
  steps: number;
  avg_render_s: number;
  peak_vram_gb: number;
  controller_decode_tok_s: number;
  gate_score: string;
  renders: MultimodalRenderV2[];
}

export interface CanonicalBundleV2 {
  schema_version: '2.0.0';
  generated_at_utc: string;
  namespace: 'eriktonon';
  hub_url: string;
  repo_url: string;
  explorer_url: string;
  summary: {
    total_ollama_repos: number;
    total_images_tested: number;
    total_llm_vlm_models: number;
    total_dit_image_models: number;
    total_official_runs: number;
    total_community_runs: number;
    total_routerbench_models: number;
    total_routerbench_scenarios: number;
  };
  gpu_presets: GpuSpecV2[];
  scenarios: ScenarioDefV2[];
  routing_presets: RoutingPresetV2[];
  models: CatalogModelV2[];
  runs: BenchmarkRunV2[];
  multimodal_suite: {
    engines: MultimodalEngineV2[];
  };
}

export type KvQuantMode = 'fp16' | 'q8_0';

export type FitTier =
  | 'fit_native'
  | 'fit_q8_kv'
  | 'fit_moe_offload'
  | 'exceeds_vram';

export type ObservatoryTab = 'leaderboard' | 'matrix' | 'multimodal';

export interface EvaluatedModelV2 {
  model: CatalogModelV2;
  activeRun: BenchmarkRunV2 | null;
  anyRun: BenchmarkRunV2 | null;
  requiredVramGb: number;
  requiredVramFp16Gb: number;
  requiredVramQ8Gb: number;
  deltaKvGb: number;
  usableVramGb: number;
  headroomGb: number;
  fitTier: FitTier;
  requiresQ8Env: boolean;
  estimatedGpuTokS: number;
  measuredTokS: number | null;
  isSpeedQuarantined: boolean;
}
