import type { EvaluatedModelV2, ScenarioDefV2 } from '../types/benchmark';

export interface RankedRouterCandidate {
  evaluated: EvaluatedModelV2;
  domainScore: number;
  speedScore: number;
  efficiencyRatio: number;
  effectiveTokS: number;
  compositeScore: number;
}

export interface TopThreePodium {
  bestOverall: RankedRouterCandidate | null;
  speedLeader: RankedRouterCandidate | null;
  compactEfficiency: RankedRouterCandidate | null;
  allRanked: RankedRouterCandidate[];
}

export function computeModelDomainScore(
  evaluated: EvaluatedModelV2,
  selectedDomains: string[],
  allScenarios: ScenarioDefV2[]
): number {
  const { quality } = evaluated.model;
  const scoresMap = quality.scenario_scores ?? {};
  const activeDomainIds =
    selectedDomains.length > 0
      ? selectedDomains
      : allScenarios.map((s) => s.id);

  let sum = 0;
  let count = 0;
  for (const domainId of activeDomainIds) {
    const val = scoresMap[domainId];
    if (typeof val === 'number' && !Number.isNaN(val)) {
      sum += val;
      count += 1;
    }
  }

  if (count > 0) {
    return Number((sum / count).toFixed(2));
  }

  if (typeof quality.routerbench_index === 'number') {
    return Number(quality.routerbench_index.toFixed(2));
  }
  if (typeof quality.avg_scenario_score === 'number') {
    return Number(quality.avg_scenario_score.toFixed(2));
  }
  return Number(quality.precision_pct.toFixed(2));
}

/**
 * Ranks GPU-compatible text/vision models across selected D01..D10 domains
 * weighted by accuracyWeight (0..100) vs speed (100 - accuracyWeight),
 * returning 3 distinct Top-3 Bento Podium recommendations.
 */
export function computeTaskRouterPodium(
  evaluatedModels: EvaluatedModelV2[],
  selectedDomains: string[],
  allScenarios: ScenarioDefV2[],
  accuracyWeightPct: number
): TopThreePodium {
  const clampedAccWeight = Math.min(100, Math.max(0, accuracyWeightPct)) / 100;
  const speedWeight = 1 - clampedAccWeight;

  // Filter out pure image synthesis DiT models and incompatible models
  const playable = evaluatedModels.filter(
    (item) =>
      item.model.modality !== 'dit_hybrid' && item.fitTier !== 'exceeds_vram'
  );

  if (playable.length === 0) {
    return {
      bestOverall: null,
      speedLeader: null,
      compactEfficiency: null,
      allRanked: [],
    };
  }

  const effectiveSpeeds = playable.map(
    (item) => item.measuredTokS ?? item.estimatedGpuTokS
  );
  const maxTokS = Math.max(10, ...effectiveSpeeds);

  const candidates: RankedRouterCandidate[] = playable.map((evaluated) => {
    const domainScore = computeModelDomainScore(
      evaluated,
      selectedDomains,
      allScenarios
    );
    const effectiveTokS = evaluated.measuredTokS ?? evaluated.estimatedGpuTokS;

    // Log-compressed + linear blend speed normalization [0..100]
    const linearNorm = (effectiveTokS / maxTokS) * 100;
    const logNorm =
      (Math.log1p(effectiveTokS) / Math.log1p(maxTokS)) * 100;
    const speedScore = Number((0.55 * linearNorm + 0.45 * logNorm).toFixed(2));

    const truthBonus =
      evaluated.model.quality.hallucination_rate_pct === 0 &&
      evaluated.model.quality.zero_refusal_pass
        ? 1.5
        : 0;
    const residencyPenalty =
      evaluated.fitTier === 'fit_moe_offload'
        ? 10.0
        : evaluated.fitTier === 'fit_q8_kv'
          ? 1.2
          : 0;

    const compositeScore = Number(
      (
        clampedAccWeight * domainScore +
        speedWeight * speedScore +
        truthBonus -
        residencyPenalty
      ).toFixed(2)
    );

    const efficiencyRatio = Number(
      (domainScore / Math.max(1.0, evaluated.requiredVramGb)).toFixed(2)
    );

    return {
      evaluated,
      domainScore,
      speedScore,
      efficiencyRatio,
      effectiveTokS,
      compositeScore,
    };
  });

  const allRanked = [...candidates].sort(
    (a, b) =>
      b.compositeScore - a.compositeScore ||
      b.domainScore - a.domainScore ||
      b.effectiveTokS - a.effectiveTokS
  );

  const bestOverall = allRanked[0] ?? null;
  const usedIds = new Set<string>();
  if (bestOverall) {
    usedIds.add(bestOverall.evaluated.model.model_id);
  }

  // #2 Speed Pareto Leader: fastest model among remaining with respectable domain quality (>= 72% of best)
  const qualityFloor = bestOverall ? bestOverall.domainScore * 0.72 : 0;
  const remainingForSpeed = allRanked.filter(
    (c) => !usedIds.has(c.evaluated.model.model_id)
  );
  const qualityQualifiedForSpeed = remainingForSpeed.filter(
    (c) => c.domainScore >= qualityFloor
  );
  const speedPool =
    qualityQualifiedForSpeed.length > 0
      ? qualityQualifiedForSpeed
      : remainingForSpeed;

  const speedLeader =
    [...speedPool].sort(
      (a, b) =>
        b.effectiveTokS - a.effectiveTokS || b.domainScore - a.domainScore
    )[0] ?? null;

  if (speedLeader) {
    usedIds.add(speedLeader.evaluated.model.model_id);
  }

  // #3 Compact Efficiency Pick: highest quality-per-GB among remaining models (preferring smaller VRAM footprint)
  const remainingForCompact = allRanked.filter(
    (c) => !usedIds.has(c.evaluated.model.model_id)
  );
  const smallerFootprintPool = bestOverall
    ? remainingForCompact.filter(
        (c) =>
          c.evaluated.requiredVramGb <
          bestOverall.evaluated.requiredVramGb * 0.92
      )
    : remainingForCompact;
  const compactPool =
    smallerFootprintPool.length > 0
      ? smallerFootprintPool
      : remainingForCompact;

  const compactEfficiency =
    [...compactPool].sort(
      (a, b) =>
        b.efficiencyRatio - a.efficiencyRatio ||
        a.evaluated.requiredVramGb - b.evaluated.requiredVramGb
    )[0] ?? null;

  return {
    bestOverall,
    speedLeader,
    compactEfficiency,
    allRanked,
  };
}
