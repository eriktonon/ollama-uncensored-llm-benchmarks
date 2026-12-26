import { describe, expect, it } from 'vitest';
import {
  classifyModelFit,
  computeRequiredVramGb,
  computeUsableVramGb,
  CUDA_METAL_OVERHEAD_GB,
  deltaKvGb,
  evaluateCatalogForGpu,
  formatAppleSysctlCommand,
  groupGpuPresets,
} from '../lib/vram';
import { SAMPLE_CANONICAL_BUNDLE_V2 } from '../test/fixtures';

describe('VRAM & KV-Cache Calculator Math (Module 1)', () => {
  it('clamps deltaKvGb >= 0 when selectedCtx <= contextTestedTokens', () => {
    expect(deltaKvGb(4096, 8192, 2.4, 'fp16')).toBe(0);
    expect(deltaKvGb(8192, 8192, 2.4, 'fp16')).toBe(0);
    expect(deltaKvGb(4096, 8192, 2.4, 'q8_0')).toBe(0);
  });

  it('scales deltaKvGb linearly in FP16 and by 0.55x in Q8_0 above context_tested_tokens', () => {
    // Extra 24576 tokens (0.75 * 32768) * 2.0 GB/32k = 1.5 GB in FP16
    const fp16 = deltaKvGb(32768, 8192, 2.0, 'fp16');
    expect(fp16).toBeCloseTo(1.5, 4);

    // Scaled by 0.55 in Q8_0 = 0.825 GB
    const q8 = deltaKvGb(32768, 8192, 2.0, 'q8_0');
    expect(q8).toBeCloseTo(1.5 * 0.55, 4);
  });

  it('computes exact requiredVramGb = base_vram_gb + deltaKvGb + 0.65', () => {
    const model = {
      base_vram_gb: 13.0,
      context_tested_tokens: 8192,
      kv_gb_per_32k_fp16: 2.0,
    };
    expect(CUDA_METAL_OVERHEAD_GB).toBe(0.65);
    expect(computeRequiredVramGb(model, 8192, 'fp16')).toBeCloseTo(13.65, 4);
    expect(computeRequiredVramGb(model, 32768, 'fp16')).toBeCloseTo(
      13.0 + 1.5 + 0.65,
      4
    );
    expect(computeRequiredVramGb(model, 32768, 'q8_0')).toBeCloseTo(
      13.0 + 0.825 + 0.65,
      4
    );
  });

  it('applies Apple Silicon Metal 0.75x default wired limit and 0.88x sysctl boost accurately', () => {
    const m4Pro24 = SAMPLE_CANONICAL_BUNDLE_V2.gpu_presets.find(
      (g) => g.id === 'mac-m4pro-24g'
    )!;
    expect(computeUsableVramGb(m4Pro24, false, null)).toBeCloseTo(18.0, 4);
    expect(computeUsableVramGb(m4Pro24, true, null)).toBeCloseTo(21.12, 4);

    // 24576 MiB * 0.88 = 21626.88 -> 21627
    expect(formatAppleSysctlCommand(m4Pro24, null)).toBe(
      'sudo sysctl iogpu.wired_limit_mb=21627'
    );
  });

  it('groups GPU presets into NVIDIA Consumer, Apple Unified Memory, AMD ROCm, and Datacenter', () => {
    const grouped = groupGpuPresets(SAMPLE_CANONICAL_BUNDLE_V2.gpu_presets);
    expect(grouped['NVIDIA Consumer'].map((g) => g.id)).toContain(
      'rtx5080-16g'
    );
    expect(grouped['Apple Unified Memory'].map((g) => g.id)).toContain(
      'mac-m4pro-24g'
    );
    expect(grouped['AMD ROCm'].map((g) => g.id)).toContain('rx7900xtx-24g');
    expect(grouped['Datacenter'].map((g) => g.id)).toEqual(
      expect.arrayContaining(['tesla-t4-15g', 'a100-40g', 'h100-80g'])
    );
  });

  it('assigns all 4 fit badges (fit_native, fit_q8_kv, fit_moe_offload, exceeds_vram) on RTX 5080 16GB', () => {
    const rtx5080 = SAMPLE_CANONICAL_BUNDLE_V2.gpu_presets.find(
      (g) => g.id === 'rtx5080-16g'
    )!;
    const usable = computeUsableVramGb(rtx5080, false, null); // 16 * 0.92 = 14.72 GB
    expect(usable).toBeCloseTo(14.72, 2);

    const evaluated = evaluateCatalogForGpu(
      SAMPLE_CANONICAL_BUNDLE_V2.models,
      SAMPLE_CANONICAL_BUNDLE_V2.runs,
      rtx5080,
      {
        selectedCtx: 32768,
        kvQuant: 'fp16',
        appleWiredBoost88: false,
        customVramOverrideGb: null,
        includeOffloadRuns: false,
      }
    );

    const byId = new Map(evaluated.map((e) => [e.model.model_id, e]));

    // 1. Qwen3 14B: 9.6 + 1.65 + 0.65 = 11.90 GB <= 14.72 GB -> fit_native
    expect(
      byId.get('eriktonon/qwen3-14b-abliterated:q4_k_m')?.fitTier
    ).toBe('fit_native');

    // 2. Gemma3 27B: FP16 = 13.0 + 1.5 + 0.65 = 15.15 GB (> 14.72), Q8_0 = 13.0 + 0.825 + 0.65 = 14.475 GB (<= 14.72) -> fit_q8_kv
    expect(
      byId.get('eriktonon/gemma3-27b-it-abliterated:q3_k_m')?.fitTier
    ).toBe('fit_q8_kv');

    // 3. Qwen3 Coder 30B-A3B MoE: 18.4 + 0.65 = 19.05 GB (> 14.72), active ~ 3.3/30.5 * 18.4 + 0.65 = 2.64 GB <= 14.72 -> fit_moe_offload
    expect(
      byId.get('eriktonon/qwen3-coder-30b-a3b-abliterated:q4_k_m')?.fitTier
    ).toBe('fit_moe_offload');

    // 4. Llama 3.3 70B Dense: 42.5 GB -> exceeds_vram
    expect(
      byId.get('eriktonon/llama3.3-70b-abliterated:q4_k_m')?.fitTier
    ).toBe('exceeds_vram');

    // Direct check on classifyModelFit helper
    const denseHuge = classifyModelFit(
      {
        arch_class: 'dense',
        base_vram_gb: 45,
        context_tested_tokens: 8192,
        kv_gb_per_32k_fp16: 4,
        params_active_b: 70,
        params_total_b: 70,
      },
      14.72,
      32768
    );
    expect(denseHuge.fitTier).toBe('exceeds_vram');
  });
});
