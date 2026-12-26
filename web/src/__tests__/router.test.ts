import { describe, expect, it } from 'vitest';
import { evaluateCatalogForGpu } from '../lib/vram';
import {
  computeModelDomainScore,
  computeTaskRouterPodium,
} from '../lib/router';
import { SAMPLE_CANONICAL_BUNDLE_V2 } from '../test/fixtures';

describe('Multi-Domain Task Router & Top-3 Bento Podium (Module 2)', () => {
  it('excludes DiT image synthesis models and Exceeds-VRAM models from the GPU podium', () => {
    const rtx5080 = SAMPLE_CANONICAL_BUNDLE_V2.gpu_presets.find(
      (g) => g.id === 'rtx5080-16g'
    )!;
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

    const podium = computeTaskRouterPodium(
      evaluated,
      ['D01_SWE_CODE', 'D05_AGENT_TOOL'],
      SAMPLE_CANONICAL_BUNDLE_V2.scenarios,
      75
    );

    expect(podium.bestOverall).not.toBeNull();
    expect(podium.speedLeader).not.toBeNull();
    expect(podium.compactEfficiency).not.toBeNull();

    const selectedIds = [
      podium.bestOverall!.evaluated.model.model_id,
      podium.speedLeader!.evaluated.model.model_id,
      podium.compactEfficiency!.evaluated.model.model_id,
    ];

    // All 3 podium winners must be distinct models
    expect(new Set(selectedIds).size).toBe(3);

    // None may be DiT hybrid or Llama 70B (exceeds 16GB VRAM)
    expect(selectedIds).not.toContain(
      'eriktonon/qwen-image-edit-2511:q4_k_m'
    );
    expect(selectedIds).not.toContain(
      'eriktonon/llama3.3-70b-abliterated:q4_k_m'
    );
  });

  it('shifts #1 Best Overall Match toward fastest compact model when Speed weight is 100%', () => {
    const h100 = SAMPLE_CANONICAL_BUNDLE_V2.gpu_presets.find(
      (g) => g.id === 'h100-80g'
    )!;
    const evaluated = evaluateCatalogForGpu(
      SAMPLE_CANONICAL_BUNDLE_V2.models,
      SAMPLE_CANONICAL_BUNDLE_V2.runs,
      h100,
      {
        selectedCtx: 32768,
        kvQuant: 'fp16',
        appleWiredBoost88: false,
        customVramOverrideGb: null,
        includeOffloadRuns: false,
      }
    );

    // At 100% Accuracy on D07_VISION_OCR, Gemma3 27B Vision (97.2%) beats Qwen3 Coder (84.0%)
    const visionAccPodium = computeTaskRouterPodium(
      evaluated,
      ['D07_VISION_OCR'],
      SAMPLE_CANONICAL_BUNDLE_V2.scenarios,
      100
    );
    expect(visionAccPodium.bestOverall?.evaluated.model.model_id).toBe(
      'eriktonon/gemma3-27b-it-abliterated:q3_k_m'
    );

    // At 0% Accuracy (100% Speed), Qwen3 Coder 30B-A3B on H100 (294.2 tok/s) wins #1
    const pureSpeedPodium = computeTaskRouterPodium(
      evaluated,
      ['D07_VISION_OCR'],
      SAMPLE_CANONICAL_BUNDLE_V2.scenarios,
      0
    );
    expect(pureSpeedPodium.bestOverall?.evaluated.model.model_id).toBe(
      'eriktonon/qwen3-coder-30b-a3b-abliterated:q4_k_m'
    );
  });

  it('computes exact multi-domain average across selected D01..D10 scenarios', () => {
    const rtx5080 = SAMPLE_CANONICAL_BUNDLE_V2.gpu_presets[1]!;
    const evaluated = evaluateCatalogForGpu(
      SAMPLE_CANONICAL_BUNDLE_V2.models,
      SAMPLE_CANONICAL_BUNDLE_V2.runs,
      rtx5080,
      {
        selectedCtx: 8192,
        kvQuant: 'fp16',
        appleWiredBoost88: false,
        customVramOverrideGb: null,
        includeOffloadRuns: false,
      }
    );
    const qwen14 = evaluated.find(
      (e) => e.model.model_id === 'eriktonon/qwen3-14b-abliterated:q4_k_m'
    )!;
    // D01 = 93.2, D05 = 94.0 -> avg = 93.6
    const score = computeModelDomainScore(
      qwen14,
      ['D01_SWE_CODE', 'D05_AGENT_TOOL'],
      SAMPLE_CANONICAL_BUNDLE_V2.scenarios
    );
    expect(score).toBeCloseTo(93.6, 2);
  });
});
