import type { EvaluatedModelV2, HardwareTier } from '../types/benchmark';

export type ParetoYMetric = 'precision' | 'routerbench';

export type MarkerShape =
  | 'circle'
  | 'diamond'
  | 'square'
  | 'triangle'
  | 'hexagon';

export interface TierVisualSpec {
  shape: MarkerShape;
  color: string;
  label: string;
}

export const TIER_VISUAL_MAP: Record<HardwareTier, TierVisualSpec> = {
  tier_entry_8g_15g: {
    shape: 'circle',
    color: '#56B4E9', // Okabe-Ito Sky Blue
    label: '8–15GB Entry',
  },
  tier_consumer_16g: {
    shape: 'diamond',
    color: '#009E73', // Okabe-Ito Bluish Green
    label: '16GB Consumer',
  },
  tier_prosumer_24g_32g: {
    shape: 'square',
    color: '#0072B2', // Okabe-Ito Blue
    label: '24–32GB Prosumer',
  },
  tier_unified_apu: {
    shape: 'triangle',
    color: '#E69F00', // Okabe-Ito Orange
    label: 'Unified APU / Metal',
  },
  tier_dc_40g_48g: {
    shape: 'hexagon',
    color: '#CC79A7', // Okabe-Ito Reddish Purple
    label: '40–48GB Datacenter',
  },
  tier_dc_80g_96g: {
    shape: 'hexagon',
    color: '#D55E00', // Okabe-Ito Vermilion
    label: '80–96GB Datacenter',
  },
};

export interface ParetoNode {
  modelId: string;
  shortName: string;
  evaluated: EvaluatedModelV2;
  xVramGb: number;
  yValue: number;
  decodeTokS: number;
  radiusPx: number;
  hwTier: HardwareTier;
  shape: MarkerShape;
  color: string;
  zeroHallucination: boolean;
  isQuarantinedOffload: boolean;
  isParetoOptimal: boolean;
}

export function computeBubbleRadius(avgDecodeTokS: number): number {
  const safeTokS = Math.max(1, avgDecodeTokS);
  const raw = 2.1 + Math.sqrt(safeTokS) * 0.72;
  return Number(Math.min(16, Math.max(4.5, raw)).toFixed(2));
}

export function resolveYMetricValue(
  evaluated: EvaluatedModelV2,
  yMetric: ParetoYMetric
): number | null {
  if (yMetric === 'routerbench') {
    return (
      evaluated.model.quality.routerbench_index ??
      evaluated.model.quality.avg_scenario_score ??
      null
    );
  }
  return evaluated.model.quality.precision_pct;
}

/**
 * Computes Pareto-optimal frontier minimizing Required VRAM (X) and maximizing Quality (Y).
 * Points with excluded_from_speed_ranking runs are quarantined out unless includeOffloadRuns is true.
 */
export function buildParetoDataset(
  evaluatedModels: EvaluatedModelV2[],
  yMetric: ParetoYMetric,
  includeOffloadRuns: boolean
): {
  nodes: ParetoNode[];
  frontier: ParetoNode[];
  quarantinedCount: number;
} {
  let quarantinedCount = 0;
  const rawNodes: ParetoNode[] = [];

  for (const item of evaluatedModels) {
    if (item.model.modality === 'dit_hybrid') {
      continue;
    }

    const run = item.activeRun ?? item.anyRun;
    const isOffload = run ? run.excluded_from_speed_ranking : false;
    if (isOffload) {
      quarantinedCount += 1;
      if (!includeOffloadRuns) {
        continue;
      }
    }

    const yVal = resolveYMetricValue(item, yMetric);
    if (yVal === null) {
      continue;
    }

    const hwTier: HardwareTier = run ? run.hw_tier : 'tier_consumer_16g';
    const decodeTokS = run ? run.avg_decode_tok_s : item.estimatedGpuTokS;
    const tierSpec = TIER_VISUAL_MAP[hwTier];

    rawNodes.push({
      modelId: item.model.model_id,
      shortName: item.model.short_name,
      evaluated: item,
      xVramGb: item.requiredVramGb,
      yValue: yVal,
      decodeTokS,
      radiusPx: computeBubbleRadius(decodeTokS),
      hwTier,
      shape: tierSpec.shape,
      color: tierSpec.color,
      zeroHallucination: item.model.quality.hallucination_rate_pct === 0,
      isQuarantinedOffload: isOffload,
      isParetoOptimal: false,
    });
  }

  // Sort ascending by X (VRAM), descending by Y (Quality) to extract upper-left Pareto frontier
  const sorted = [...rawNodes].sort(
    (a, b) =>
      a.xVramGb - b.xVramGb ||
      b.yValue - a.yValue ||
      b.decodeTokS - a.decodeTokS
  );

  const frontier: ParetoNode[] = [];
  let maxQualitySoFar = -Infinity;

  for (const node of sorted) {
    // Quarantined offload runs never define the clean Pareto frontier curve
    if (node.isQuarantinedOffload) {
      continue;
    }
    if (node.yValue > maxQualitySoFar) {
      node.isParetoOptimal = true;
      frontier.push(node);
      maxQualitySoFar = node.yValue;
    }
  }

  return {
    nodes: sorted,
    frontier,
    quarantinedCount,
  };
}

/**
 * Generates SVG step path ("M x0 y0 H x1 V y1 ...") in pixel coordinates.
 */
export function buildParetoStepSvgPath(
  frontierPointsPx: ReadonlyArray<{ x: number; y: number }>
): string {
  if (frontierPointsPx.length === 0) return '';
  const first = frontierPointsPx[0]!;
  let d = `M ${first.x.toFixed(1)} ${first.y.toFixed(1)}`;
  for (let i = 1; i < frontierPointsPx.length; i += 1) {
    const pt = frontierPointsPx[i]!;
    d += ` H ${pt.x.toFixed(1)} V ${pt.y.toFixed(1)}`;
  }
  return d;
}

export function buildShapeSvgPath(
  shape: MarkerShape,
  cx: number,
  cy: number,
  r: number
): string {
  switch (shape) {
    case 'diamond': {
      const d = r * 1.22;
      return `M ${cx} ${cy - d} L ${cx + d} ${cy} L ${cx} ${cy + d} L ${cx - d} ${cy} Z`;
    }
    case 'square': {
      const s = r * 0.92;
      return `M ${cx - s} ${cy - s} H ${cx + s} V ${cy + s} H ${cx - s} Z`;
    }
    case 'triangle': {
      const h = r * 1.25;
      const w = r * 1.18;
      return `M ${cx} ${cy - h} L ${cx + w} ${cy + h * 0.82} L ${cx - w} ${cy + h * 0.82} Z`;
    }
    case 'hexagon': {
      const pts: string[] = [];
      const rad = r * 1.12;
      for (let i = 0; i < 6; i += 1) {
        const angle = (Math.PI / 3) * i - Math.PI / 6;
        const px = cx + rad * Math.cos(angle);
        const py = cy + rad * Math.sin(angle);
        pts.push(`${i === 0 ? 'M' : 'L'} ${px.toFixed(2)} ${py.toFixed(2)}`);
      }
      return `${pts.join(' ')} Z`;
    }
    case 'circle':
    default:
      return '';
  }
}
