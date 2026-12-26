import type { CatalogModelV2, ScenarioDefV2 } from '../types/benchmark';

/**
 * Maps a [0..100] benchmark score onto one of 20 perceptual OKLCH Cividis CSS classes
 * (.cividis-0 .. .cividis-19). Focuses resolution across the practical [35..100] range
 * so subtle differences at 75..98% are immediately scannable while preserving WCAG 2.1 AA contrast.
 */
export function scoreToCividisClass(score: number): {
  className: string;
  bucketIndex: number;
  isLightSurface: boolean;
} {
  const clamped = Math.min(100, Math.max(0, score));
  // Nonlinear perceptual stretch over [30..100] -> [0..19]
  const normalized = clamped <= 30 ? 0 : (clamped - 30) / 70;
  const bucketIndex = Math.min(19, Math.max(0, Math.floor(normalized * 19.99)));
  return {
    className: `cividis-${bucketIndex}`,
    bucketIndex,
    isLightSurface: bucketIndex >= 10,
  };
}

export function computeScenarioChampions(
  models: CatalogModelV2[],
  scenarios: ScenarioDefV2[]
): Record<string, number> {
  const champions: Record<string, number> = {};
  for (const scenario of scenarios) {
    let best = -Infinity;
    for (const model of models) {
      const val = model.quality.scenario_scores?.[scenario.id];
      if (typeof val === 'number' && val > best) {
        best = val;
      }
    }
    if (best > -Infinity) {
      champions[scenario.id] = best;
    }
  }
  return champions;
}
