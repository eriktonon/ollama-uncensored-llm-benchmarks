# Architecture Spine — `ollama-uncensored-llm-benchmarks` (v2.0)

- **Paradigm**: Functional Build-Time Data Derivation in Rust (`crates/ollama-bench`) + Declarative Zero-Backend UI in TypeScript (`web/`)
- **Altitude**: System
- **Binds**: `docs/SPEC.md`, `data/schema/benchmark.schema.v2.json`, `data/schema/gpu_specs.v2.json`
- **License**: `Apache-2.0`

---

## 1. Architectural Invariants (`AD-1` .. `AD-5`)

### AD-1: Normalized Canonical JSON v2 & Extinction of Count-Named Files
- **Binds**: `data/catalog/models.v2.json`, `data/runs/official/official_runs.v2.json`, `data/runs/community/*.json`, `data/scenarios/specialization_matrix.v2.json`, `data/dist/benchmarks.canonical.v2.json`
- **Prevents**: Duplicated count-suffixed files (`master_benchmark_17/23/33/41/43/44/46_models.{json,csv}`) and dual-write drift.
- **Rule**: Only `ollama-bench compile` writes `data/dist/benchmarks.canonical.v2.json`, `data/dist/benchmarks.flat.v2.csv`, `web/public/data/benchmarks.canonical.v2.json`, and `assets/svg_01..04.{dark,light}.svg`. CI fails if `git diff --exit-code data/dist/ assets/*.svg` is non-empty after compilation.

### AD-2: Orthogonal Hardware Tier & VRAM Residency Quarantine
- **Binds**: `BenchmarkRunV2.hw_tier` and `BenchmarkRunV2.residency_mode`
- **Prevents**: PCIe CPU-offload runs (e.g., `30B` model on `Tesla T4 15GB` at `1.5 tok/s`) from distorting GPU speed rankings alongside full-VRAM `H100 80GB` (`330.6 tok/s`) or `RTX 5080 16GB` runs.
- **Rule**: Any run where `gpu_offload_pct < 99.0` (or `base_vram_gb > gpu_vram_gb` on discrete PCIe GPUs) MUST be marked `residency_mode = "partial_cpu_offload"` and `excluded_from_speed_ranking = true`.

### AD-3: Zero-Wasm Static Data Engine (`<= 120 KB` Brotli Wire Budget)
- **Binds**: `web/` frontend bundle
- **Prevents**: Shipping multi-megabyte WebAssembly SQL engines (`DuckDB-Wasm` `9.6 MB` br) or heavy Canvas charting libraries (`ECharts` `340 KB` br) for `< 5,000` benchmark records.
- **Rule**: `web/` uses Vite 6 + React 19 + TypeScript Strict + Tailwind CSS v4 + custom accessible `<svg>` charts (`aria-label`, keyboard navigation, Okabe-Ito & OKLCH Cividis scales).

### AD-4: Pure-Rust Zero-OpenSSL `ollama-bench` CLI & Content-Addressed Inbox
- **Binds**: `crates/ollama-bench/` and `data/runs/community/<sha256_12>.json`
- **Prevents**: Monolithic JSON merge conflicts in community PRs, OpenSSL cross-compilation failures, and forged benchmark numbers.
- **Rule**: Every community run lives in an immutable `<sha256_12>.json` file and must pass 5 CI gates:
  1. **Schema v2 Validation**;
  2. **Registry Digest Match** (`registry.ollama.ai/v2/eriktonon/<repo>/manifests/<tag>` when `--check-registry` is enabled);
  3. **VRAM Residency Classification** (`/api/ps` `size_vram / size`);
  4. **Roofline Physics Ceiling** (`avg_decode_tok_s <= 1.15 * (gpu_mem_bw_gbps / active_weight_bytes_gb)`);
  5. **Fail-Closed Zero-PII / RFC1918 Sanitizer**.

### AD-5: Modality Separation (`llm | vlm | dit_hybrid`)
- **Binds**: `CatalogModelV2.modality` and `CanonicalBundleV2.multimodal_suite`
- **Prevents**: Mixing Diffusion DiT synthesis latency (`s/image` at `1024x1024`) with autoregressive text token speed (`tok/s`).

---

## 2. Frozen Canonical Bundle Contract (`data/dist/benchmarks.canonical.v2.json`)

Both `crates/ollama-bench` (producer) and `web/src/types/benchmark.ts` (consumer) MUST adhere strictly to this JSON structure:

```typescript
export type HardwareTier =
  | "tier_entry_8g_15g"
  | "tier_consumer_16g"
  | "tier_prosumer_24g_32g"
  | "tier_dc_40g_48g"
  | "tier_dc_80g_96g"
  | "tier_unified_apu";

export type ResidencyMode =
  | "full_vram"
  | "unified_memory"
  | "partial_cpu_offload"
  | "cpu_only";

export type Modality = "llm" | "vlm" | "dit_hybrid";

export type ArchClass =
  | "dense"
  | "sparse_moe"
  | "hybrid_ssm_moe"
  | "linear_attention_moe"
  | "ternary_q2_0"
  | "vlm_dit";

export interface GpuSpecV2 {
  id: string;
  name: string;
  vendor: "nvidia" | "apple" | "amd";
  backend: "cuda" | "metal" | "rocm";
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
  source: "official_foundry" | "community_verified";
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
  schema_version: "2.0.0";
  generated_at_utc: string;
  namespace: "eriktonon";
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
```
