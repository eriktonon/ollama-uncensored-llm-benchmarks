import type {
  ArchClass,
  BenchmarkRunV2,
  CatalogModelV2,
  EvaluatedModelV2,
  FitTier,
  GpuSpecV2,
  HardwareTier,
  KvQuantMode,
} from '../types/benchmark';

export const CUDA_METAL_OVERHEAD_GB = 0.65;
export const KV_Q8_SCALE = 0.55;
export const APPLE_DEFAULT_WIRED_FACTOR = 0.75;
export const APPLE_BOOSTED_WIRED_FACTOR = 0.88;

export type GpuPresetGroup =
  | 'NVIDIA Consumer'
  | 'Apple Unified Memory'
  | 'AMD ROCm'
  | 'Datacenter';

const MOE_ARCH_CLASSES: ReadonlySet<ArchClass> = new Set<ArchClass>([
  'sparse_moe',
  'hybrid_ssm_moe',
  'linear_attention_moe',
]);

/**
 * Computes additional KV-Cache VRAM above the tested context window.
 * Clamped >= 0, scaled by 0.55 when kvQuant === 'q8_0'.
 */
export function deltaKvGb(
  selectedCtx: number,
  contextTestedTokens: number,
  kvGbPer32kFp16: number,
  kvQuant: KvQuantMode
): number {
  const extraTokens = Math.max(0, selectedCtx - contextTestedTokens);
  if (extraTokens <= 0 || kvGbPer32kFp16 <= 0) {
    return 0;
  }
  const fp16Delta = (extraTokens / 32768) * kvGbPer32kFp16;
  const scale = kvQuant === 'q8_0' ? KV_Q8_SCALE : 1.0;
  return Math.max(0, fp16Delta * scale);
}

/**
 * Exact Dynamic VRAM Equation:
 * requiredVramGb = model.base_vram_gb + deltaKvGb(...) + 0.65
 */
export function computeRequiredVramGb(
  model: Pick<
    CatalogModelV2,
    'base_vram_gb' | 'context_tested_tokens' | 'kv_gb_per_32k_fp16'
  >,
  selectedCtx: number,
  kvQuant: KvQuantMode
): number {
  const kvDelta = deltaKvGb(
    selectedCtx,
    model.context_tested_tokens,
    model.kv_gb_per_32k_fp16,
    kvQuant
  );
  return Number((model.base_vram_gb + kvDelta + CUDA_METAL_OVERHEAD_GB).toFixed(4));
}

export function computeUsableVramGb(
  gpu: GpuSpecV2,
  appleWiredBoost88: boolean,
  customVramOverrideGb: number | null
): number {
  const totalVramGb = customVramOverrideGb ?? gpu.vram_gb;
  const isAppleMetal = gpu.vendor === 'apple' || gpu.backend === 'metal';
  const effectiveFactor = isAppleMetal
    ? appleWiredBoost88
      ? APPLE_BOOSTED_WIRED_FACTOR
      : gpu.usable_vram_factor
    : customVramOverrideGb !== null
      ? gpu.usable_vram_factor
      : gpu.usable_vram_factor;
  return Number((totalVramGb * effectiveFactor).toFixed(4));
}

export function formatAppleSysctlCommand(
  gpu: GpuSpecV2,
  customVramOverrideGb: number | null
): string {
  const baseMib =
    customVramOverrideGb !== null
      ? Math.round(customVramOverrideGb * 1024)
      : gpu.vram_mib;
  const targetMib = Math.round(baseMib * APPLE_BOOSTED_WIRED_FACTOR);
  return `sudo sysctl iogpu.wired_limit_mb=${targetMib}`;
}

export function classifyGpuPresetGroup(gpu: GpuSpecV2): GpuPresetGroup {
  if (gpu.vendor === 'apple' || gpu.backend === 'metal') {
    return 'Apple Unified Memory';
  }
  if (gpu.vendor === 'amd' || gpu.backend === 'rocm') {
    return 'AMD ROCm';
  }
  const isDatacenterTier =
    gpu.hw_tier === 'tier_dc_40g_48g' ||
    gpu.hw_tier === 'tier_dc_80g_96g' ||
    gpu.id.startsWith('tesla-') ||
    gpu.id.startsWith('nvidia-l4') ||
    gpu.id.startsWith('a100-') ||
    gpu.id.startsWith('h100-') ||
    gpu.id.startsWith('l40s-') ||
    gpu.id.startsWith('blackwell-');
  if (isDatacenterTier) {
    return 'Datacenter';
  }
  return 'NVIDIA Consumer';
}

export function groupGpuPresets(
  presets: GpuSpecV2[]
): Record<GpuPresetGroup, GpuSpecV2[]> {
  const groups: Record<GpuPresetGroup, GpuSpecV2[]> = {
    'NVIDIA Consumer': [],
    'Apple Unified Memory': [],
    'AMD ROCm': [],
    Datacenter: [],
  };
  for (const gpu of presets) {
    groups[classifyGpuPresetGroup(gpu)].push(gpu);
  }
  return groups;
}

export function isMoeModel(
  model: Pick<CatalogModelV2, 'arch_class' | 'params_active_b' | 'params_total_b'>
): boolean {
  return (
    MOE_ARCH_CLASSES.has(model.arch_class) ||
    model.params_active_b < model.params_total_b * 0.65
  );
}

/**
 * Classifies model into one of the 4 accessible Okabe-Ito fit badges:
 * 1. fit_native: Fits 100% in usable GPU VRAM at full FP16 KV-cache
 * 2. fit_q8_kv: Exceeds FP16 ceiling, but fits 100% in VRAM when KV-cache is Q8_0 (0.55x)
 * 3. fit_moe_offload: Sparse MoE where active experts + Q8 KV fit in VRAM and total <= 2.35x usable VRAM
 * 4. exceeds_vram: Cannot fit without severe PCIe/swap thrashing
 */
export function classifyModelFit(
  model: Pick<
    CatalogModelV2,
    | 'arch_class'
    | 'base_vram_gb'
    | 'context_tested_tokens'
    | 'kv_gb_per_32k_fp16'
    | 'params_active_b'
    | 'params_total_b'
  >,
  usableVramGb: number,
  selectedCtx: number
): {
  fitTier: FitTier;
  requiredFp16Gb: number;
  requiredQ8Gb: number;
} {
  const requiredFp16Gb = computeRequiredVramGb(model, selectedCtx, 'fp16');
  const requiredQ8Gb = computeRequiredVramGb(model, selectedCtx, 'q8_0');

  if (requiredFp16Gb <= usableVramGb) {
    return { fitTier: 'fit_native', requiredFp16Gb, requiredQ8Gb };
  }

  if (requiredQ8Gb <= usableVramGb) {
    return { fitTier: 'fit_q8_kv', requiredFp16Gb, requiredQ8Gb };
  }

  if (isMoeModel(model)) {
    const activeRatio = Math.min(
      1,
      Math.max(0.08, model.params_active_b / Math.max(0.1, model.params_total_b))
    );
    const activeExpertVramGb =
      model.base_vram_gb * activeRatio +
      deltaKvGb(
        selectedCtx,
        model.context_tested_tokens,
        model.kv_gb_per_32k_fp16,
        'q8_0'
      ) +
      CUDA_METAL_OVERHEAD_GB;

    if (
      activeExpertVramGb <= usableVramGb &&
      requiredQ8Gb <= usableVramGb * 2.4
    ) {
      return { fitTier: 'fit_moe_offload', requiredFp16Gb, requiredQ8Gb };
    }
  }

  return { fitTier: 'exceeds_vram', requiredFp16Gb, requiredQ8Gb };
}

export function inferCustomTier(vramGb: number, baseTier: HardwareTier): HardwareTier {
  if (baseTier === 'tier_unified_apu') return 'tier_unified_apu';
  if (vramGb <= 15) return 'tier_entry_8g_15g';
  if (vramGb <= 18) return 'tier_consumer_16g';
  if (vramGb <= 36) return 'tier_prosumer_24g_32g';
  if (vramGb <= 56) return 'tier_dc_40g_48g';
  return 'tier_dc_80g_96g';
}

export function selectModelRuns(
  model: CatalogModelV2,
  runsByModel: Map<string, BenchmarkRunV2[]>,
  runsById: Map<string, BenchmarkRunV2>,
  targetTier: HardwareTier,
  includeOffloadRuns: boolean
): {
  activeRun: BenchmarkRunV2 | null;
  anyRun: BenchmarkRunV2 | null;
  isSpeedQuarantined: boolean;
} {
  const modelRuns = runsByModel.get(model.model_id) ?? [];
  const primaryRun = runsById.get(model.primary_run_id) ?? modelRuns[0] ?? null;

  const eligibleRuns = includeOffloadRuns
    ? modelRuns
    : modelRuns.filter((r) => !r.excluded_from_speed_ranking);

  const tierMatch = eligibleRuns.find((r) => r.hw_tier === targetTier);
  if (tierMatch) {
    return {
      activeRun: tierMatch,
      anyRun: primaryRun,
      isSpeedQuarantined: false,
    };
  }

  if (
    primaryRun &&
    (includeOffloadRuns || !primaryRun.excluded_from_speed_ranking)
  ) {
    return {
      activeRun: primaryRun,
      anyRun: primaryRun,
      isSpeedQuarantined: false,
    };
  }

  if (eligibleRuns.length > 0) {
    const fastestEligible = [...eligibleRuns].sort(
      (a, b) => b.avg_decode_tok_s - a.avg_decode_tok_s
    )[0]!;
    return {
      activeRun: fastestEligible,
      anyRun: primaryRun,
      isSpeedQuarantined: false,
    };
  }

  return {
    activeRun: null,
    anyRun: primaryRun,
    isSpeedQuarantined: primaryRun !== null && primaryRun.excluded_from_speed_ranking,
  };
}

/**
 * Estimates memory-bandwidth Roofline decode throughput (tok/s) for the selected GPU
 * using active weight bytes (~ base_vram_gb * (params_active_b / params_total_b)).
 */
export function estimateRooflineTokS(
  model: CatalogModelV2,
  gpu: GpuSpecV2,
  fitTier: FitTier
): number {
  const activeRatio = Math.min(
    1,
    Math.max(0.05, model.params_active_b / Math.max(0.1, model.params_total_b))
  );
  const activeWeightBytesGb = Math.max(0.35, model.base_vram_gb * activeRatio);
  const efficiencyFactor = gpu.backend === 'metal' ? 0.66 : 0.72;
  const rawTokS = (gpu.mem_bw_gbps / activeWeightBytesGb) * efficiencyFactor;

  if (fitTier === 'fit_moe_offload') {
    return Number(Math.max(4, rawTokS * 0.34).toFixed(1));
  }
  if (fitTier === 'exceeds_vram') {
    return Number(Math.max(1.2, rawTokS * 0.08).toFixed(1));
  }
  return Number(Math.min(480, Math.max(2, rawTokS)).toFixed(1));
}

export function evaluateCatalogForGpu(
  models: CatalogModelV2[],
  runs: BenchmarkRunV2[],
  gpu: GpuSpecV2,
  options: {
    selectedCtx: number;
    kvQuant: KvQuantMode;
    appleWiredBoost88: boolean;
    customVramOverrideGb: number | null;
    includeOffloadRuns: boolean;
  }
): EvaluatedModelV2[] {
  const usableVramGb = computeUsableVramGb(
    gpu,
    options.appleWiredBoost88,
    options.customVramOverrideGb
  );
  const effectiveTier =
    options.customVramOverrideGb !== null
      ? inferCustomTier(options.customVramOverrideGb, gpu.hw_tier)
      : gpu.hw_tier;

  const runsByModel = new Map<string, BenchmarkRunV2[]>();
  const runsById = new Map<string, BenchmarkRunV2>();
  for (const run of runs) {
    runsById.set(run.run_id, run);
    const list = runsByModel.get(run.model_id);
    if (list) {
      list.push(run);
    } else {
      runsByModel.set(run.model_id, [run]);
    }
  }

  return models.map((model) => {
    const requiredVramGb = computeRequiredVramGb(
      model,
      options.selectedCtx,
      options.kvQuant
    );
    const deltaKv = deltaKvGb(
      options.selectedCtx,
      model.context_tested_tokens,
      model.kv_gb_per_32k_fp16,
      options.kvQuant
    );
    const { fitTier, requiredFp16Gb, requiredQ8Gb } = classifyModelFit(
      model,
      usableVramGb,
      options.selectedCtx
    );
    const { activeRun, anyRun, isSpeedQuarantined } = selectModelRuns(
      model,
      runsByModel,
      runsById,
      effectiveTier,
      options.includeOffloadRuns
    );

    const estimatedGpuTokS = estimateRooflineTokS(model, gpu, fitTier);
    const measuredTokS = activeRun ? activeRun.avg_decode_tok_s : null;
    const headroomGb = Number((usableVramGb - requiredVramGb).toFixed(2));
    const requiresQ8Env = options.kvQuant === 'q8_0' || fitTier === 'fit_q8_kv';

    return {
      model,
      activeRun,
      anyRun,
      requiredVramGb,
      requiredVramFp16Gb: requiredFp16Gb,
      requiredVramQ8Gb: requiredQ8Gb,
      deltaKvGb: Number(deltaKv.toFixed(3)),
      usableVramGb,
      headroomGb,
      fitTier,
      requiresQ8Env,
      estimatedGpuTokS,
      measuredTokS,
      isSpeedQuarantined,
    };
  });
}
