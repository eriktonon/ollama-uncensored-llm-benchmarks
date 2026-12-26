import { describe, expect, it } from 'vitest';
import { evaluateCatalogForGpu } from '../lib/vram';
import {
  buildParetoDataset,
  buildParetoStepSvgPath,
  buildShapeSvgPath,
  computeBubbleRadius,
  TIER_VISUAL_MAP,
} from '../lib/pareto';
import { SAMPLE_CANONICAL_BUNDLE_V2 } from '../test/fixtures';

describe('Pareto Frontier Computation & AD-2 Offload Quarantine (Module 3)', () => {
  it('quarantines excluded_from_speed_ranking PCIe offload runs by default and includes them when toggled', () => {
    const rtx5080 = SAMPLE_CANONICAL_BUNDLE_V2.gpu_presets.find(
      (g) => g.id === 'rtx5080-16g'
    )!;

    const evalQuarantined = evaluateCatalogForGpu(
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

    const dsDefault = buildParetoDataset(evalQuarantined, 'routerbench', false);
    expect(dsDefault.quarantinedCount).toBe(1);
    expect(dsDefault.nodes.map((n) => n.modelId)).not.toContain(
      'eriktonon/llama3.3-70b-abliterated:q4_k_m'
    );

    // Every frontier point must strictly increase in quality as VRAM increases
    for (let i = 1; i < dsDefault.frontier.length; i += 1) {
      expect(dsDefault.frontier[i]!.xVramGb).toBeGreaterThanOrEqual(
        dsDefault.frontier[i - 1]!.xVramGb
      );
      expect(dsDefault.frontier[i]!.yValue).toBeGreaterThan(
        dsDefault.frontier[i - 1]!.yValue
      );
    }

    // When includeOffloadRuns = true, Llama 70B T4 offload run is visible but flagged
    const evalIncluded = evaluateCatalogForGpu(
      SAMPLE_CANONICAL_BUNDLE_V2.models,
      SAMPLE_CANONICAL_BUNDLE_V2.runs,
      rtx5080,
      {
        selectedCtx: 32768,
        kvQuant: 'fp16',
        appleWiredBoost88: false,
        customVramOverrideGb: null,
        includeOffloadRuns: true,
      }
    );
    const dsWithOffload = buildParetoDataset(evalIncluded, 'routerbench', true);
    const offloadNode = dsWithOffload.nodes.find(
      (n) => n.modelId === 'eriktonon/llama3.3-70b-abliterated:q4_k_m'
    );
    expect(offloadNode).toBeDefined();
    expect(offloadNode?.isQuarantinedOffload).toBe(true);
    expect(offloadNode?.isParetoOptimal).toBe(false);
  });

  it('maps hardware tiers onto all 5 Okabe-Ito shapes and scales bubble radius by sqrt(tok/s)', () => {
    const shapes = new Set(
      Object.values(TIER_VISUAL_MAP).map((spec) => spec.shape)
    );
    expect(shapes).toEqual(
      new Set(['circle', 'diamond', 'square', 'triangle', 'hexagon'])
    );

    expect(computeBubbleRadius(16)).toBeLessThan(computeBubbleRadius(256));
    expect(buildShapeSvgPath('diamond', 50, 50, 8)).toContain('M ');
    expect(buildShapeSvgPath('hexagon', 50, 50, 8)).toContain('Z');

    const stepPath = buildParetoStepSvgPath([
      { x: 10, y: 80 },
      { x: 40, y: 50 },
      { x: 90, y: 20 },
    ]);
    expect(stepPath).toBe('M 10.0 80.0 H 40.0 V 50.0 H 90.0 V 20.0');
  });
});
