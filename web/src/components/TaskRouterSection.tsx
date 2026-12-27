import {
  Award,
  Compass,
  Gauge,
  GitCompare,
  Layers,
  ShieldCheck,
  Sliders,
  Terminal,
  Zap,
} from 'lucide-react';
import type {
  EvaluatedModelV2,
  GpuSpecV2,
  RoutingPresetV2,
  ScenarioDefV2,
} from '../types/benchmark';
import {
  computeTaskRouterPodium,
  type RankedRouterCandidate,
} from '../lib/router';
import { FitBadge } from './FitBadge';
import { useI18n } from '../i18n';

interface TaskRouterSectionProps {
  scenarios: ScenarioDefV2[];
  routingPresets: RoutingPresetV2[];
  selectedDomains: string[];
  onChangeDomains: (domains: string[]) => void;
  accuracyWeight: number;
  onChangeAccuracyWeight: (weight: number) => void;
  evaluatedModels: EvaluatedModelV2[];
  selectedGpu: GpuSpecV2;
  compareList: string[];
  onToggleCompare: (modelId: string) => void;
  onOpenConfig: (modelId: string) => void;
}

function setsEqual(a: readonly string[], b: readonly string[]): boolean {
  if (a.length !== b.length) return false;
  const setB = new Set(b);
  return a.every((x) => setB.has(x));
}

export function TaskRouterSection({
  scenarios,
  routingPresets,
  selectedDomains,
  onChangeDomains,
  accuracyWeight,
  onChangeAccuracyWeight,
  evaluatedModels,
  selectedGpu,
  compareList,
  onToggleCompare,
  onOpenConfig,
}: TaskRouterSectionProps) {
  const { t, fmt, scenarioShort, scenarioTitle, presetTitle } = useI18n();

  const matchedPreset =
    selectedDomains.length > 0
      ? routingPresets.find((p) => setsEqual(p.domains, selectedDomains)) ?? null
      : null;

  const podium = computeTaskRouterPodium(
    evaluatedModels,
    selectedDomains,
    scenarios,
    accuracyWeight
  );

  const handleToggleDomain = (domainId: string) => {
    if (selectedDomains.includes(domainId)) {
      onChangeDomains(selectedDomains.filter((d) => d !== domainId));
    } else {
      onChangeDomains([...selectedDomains, domainId]);
    }
  };

  const handleSelectPreset = (presetId: string) => {
    if (!presetId) {
      onChangeDomains([]);
      return;
    }
    const found = routingPresets.find((p) => p.id === presetId);
    if (found) {
      onChangeDomains([...found.domains]);
    }
  };

  const speedWeight = 100 - accuracyWeight;

  return (
    <section
      id="task-router"
      aria-labelledby="task-router-heading"
      className="space-y-4"
    >
      <div className="rounded-xl border border-hairline surface-1 p-4 sm:p-5 space-y-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Compass
                className="h-4 w-4 shrink-0 text-[#009E73]"
                aria-hidden="true"
              />
              <h2
                id="task-router-heading"
                className="text-base font-bold tracking-tight ink-primary sm:text-lg"
              >
                {t.routerTitle}
              </h2>
            </div>
            <p className="mt-0.5 text-xs ink-secondary">
              {t.routerSubtitlePre}
              <code className="font-mono">D01..D10</code>
              {t.routerSubtitleMid}
              <code className="font-mono">S01..S21</code>
              {t.routerSubtitlePost}{' '}
              <strong className="ink-primary">{selectedGpu.name}</strong>.
            </p>
          </div>

          {/* Preset Dropdown & Accuracy-vs-Speed Weight Slider */}
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <div className="min-w-0 w-full sm:w-auto sm:min-w-[240px] sm:max-w-[340px]">
              <label
                htmlFor="routing-preset-select"
                className="mb-1 block text-xs font-semibold ink-secondary"
              >
                {t.routerPresetLabel}
              </label>
              <select
                id="routing-preset-select"
                value={matchedPreset?.id ?? ''}
                onChange={(e) => handleSelectPreset(e.target.value)}
                className="w-full rounded-lg border border-hairline surface-2 px-3 py-1.5 text-xs font-semibold ink-primary"
              >
                <option value="">
                  {selectedDomains.length === 0
                    ? t.routerAllBalancedOption
                    : fmt(t.routerCustomDomainsOption, {
                        count: selectedDomains.length,
                      })}
                </option>
                {routingPresets.map((preset) => (
                  <option key={preset.id} value={preset.id}>
                    {preset.id} — {presetTitle(preset.id, preset.title)}
                  </option>
                ))}
              </select>
            </div>

            <div className="min-w-0 w-full sm:w-auto sm:min-w-[220px]">
              <div className="mb-1 flex flex-wrap items-center justify-between gap-1 text-xs">
                <label
                  htmlFor="accuracy-speed-slider"
                  className="inline-flex items-center gap-1 font-semibold ink-secondary"
                >
                  <Sliders className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{t.routerAccVsSpeedLabel}</span>
                </label>
                <span className="font-mono text-xs font-semibold ink-primary tabular-nums">
                  {fmt(t.routerAccVsSpeedReadout, {
                    acc: accuracyWeight,
                    spd: speedWeight,
                  })}
                </span>
              </div>
              <input
                id="accuracy-speed-slider"
                type="range"
                min={0}
                max={100}
                step={5}
                value={accuracyWeight}
                onChange={(e) => onChangeAccuracyWeight(Number(e.target.value))}
                aria-label={fmt(t.routerAccSliderAria, {
                  acc: accuracyWeight,
                  spd: speedWeight,
                })}
                className="h-2 w-full cursor-pointer accent-[#009E73]"
              />
            </div>
          </div>
        </div>

        {/* Multi-Select Domain Chips */}
        <div
          role="group"
          aria-label={t.routerDomainsGroupAria}
          className="flex flex-wrap items-center gap-1.5"
        >
          <button
            type="button"
            aria-pressed={selectedDomains.length === 0}
            onClick={() => onChangeDomains([])}
            className={`tactile-btn rounded-lg border px-2.5 py-1 text-xs font-semibold ${
              selectedDomains.length === 0
                ? 'border-[#009E73] bg-[#009E73] text-white'
                : 'border-hairline surface-2 ink-secondary hover:ink-primary'
            }`}
          >
            {fmt(t.routerAllDomainsBtn, { count: scenarios.length })}
          </button>

          {scenarios.map((sc) => {
            const active = selectedDomains.includes(sc.id);
            const codePrefix = sc.id.split('_')[0] ?? sc.id;
            const locShort = scenarioShort(sc.id, sc.short);
            const locTitle = scenarioTitle(sc.id, sc.title);
            return (
              <button
                key={sc.id}
                type="button"
                aria-pressed={active}
                onClick={() => handleToggleDomain(sc.id)}
                title={`${locTitle} (Ref: ${sc.sota_ref})`}
                className={`tactile-btn inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-semibold ${
                  active
                    ? 'border-[#56B4E9] bg-[#0072B2] text-white'
                    : 'border-hairline surface-2 ink-secondary hover:surface-3 hover:ink-primary'
                }`}
              >
                <span className="font-mono text-[11px] opacity-85">
                  {codePrefix}
                </span>
                <span>{locShort}</span>
              </button>
            );
          })}
        </div>

        {matchedPreset && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-hairline surface-2 px-3 py-2 text-xs ink-secondary">
            <div className="min-w-0">
              <strong className="ink-primary">
                {matchedPreset.id} &middot;{' '}
                {presetTitle(matchedPreset.id, matchedPreset.title)}
              </strong>
              <span className="ml-2 font-mono text-[11px] ink-muted break-all">
                [{matchedPreset.domains.join(', ')}]
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
              <span>
                {t.routerFoundry80gRef}{' '}
                <strong className="ink-primary">
                  {matchedPreset.recommended_datacenter}
                </strong>
              </span>
              <span>
                {t.routerConsumer16gRef}{' '}
                <strong className="ink-primary">
                  {matchedPreset.recommended_consumer_16g}
                </strong>
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Top-3 Asymmetric Bento Podium */}
      {podium.bestOverall === null ? (
        <div
          role="status"
          className="rounded-xl border border-hairline surface-1 p-6 text-center text-sm ink-secondary"
        >
          {t.routerEmptyPre}{' '}
          <strong className="ink-primary">{t.routerEmptyStrong}</strong>.{' '}
          {t.routerEmptyPost}
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <PodiumBentoCard
            rankLabel={t.podiumRank1Title}
            rankSubtitle={t.podiumRank1Sub}
            candidate={podium.bestOverall}
            isPrimary
            className="lg:col-span-6"
            Icon={Award}
            accentHex="#009E73"
            inCompare={compareList.includes(
              podium.bestOverall.evaluated.model.model_id
            )}
            onToggleCompare={onToggleCompare}
            onOpenConfig={onOpenConfig}
          />

          {podium.speedLeader && (
            <PodiumBentoCard
              rankLabel={t.podiumRank2Title}
              rankSubtitle={t.podiumRank2Sub}
              candidate={podium.speedLeader}
              isPrimary={false}
              className="lg:col-span-3"
              Icon={Zap}
              accentHex="#56B4E9"
              inCompare={compareList.includes(
                podium.speedLeader.evaluated.model.model_id
              )}
              onToggleCompare={onToggleCompare}
              onOpenConfig={onOpenConfig}
            />
          )}

          {podium.compactEfficiency && (
            <PodiumBentoCard
              rankLabel={t.podiumRank3Title}
              rankSubtitle={t.podiumRank3Sub}
              candidate={podium.compactEfficiency}
              isPrimary={false}
              className="lg:col-span-3"
              Icon={Layers}
              accentHex="#E69F00"
              inCompare={compareList.includes(
                podium.compactEfficiency.evaluated.model.model_id
              )}
              onToggleCompare={onToggleCompare}
              onOpenConfig={onOpenConfig}
            />
          )}
        </div>
      )}
    </section>
  );
}

interface PodiumBentoCardProps {
  rankLabel: string;
  rankSubtitle: string;
  candidate: RankedRouterCandidate;
  isPrimary: boolean;
  className: string;
  Icon: typeof Award;
  accentHex: string;
  inCompare: boolean;
  onToggleCompare: (modelId: string) => void;
  onOpenConfig: (modelId: string) => void;
}

function PodiumBentoCard({
  rankLabel,
  rankSubtitle,
  candidate,
  isPrimary,
  className,
  Icon,
  accentHex,
  inCompare,
  onToggleCompare,
  onOpenConfig,
}: PodiumBentoCardProps) {
  const { t, fmt } = useI18n();
  const {
    evaluated,
    domainScore,
    effectiveTokS,
    compositeScore,
    efficiencyRatio,
  } = candidate;
  const { model } = evaluated;

  const vramRatioPct = Math.min(
    100,
    Math.max(
      4,
      Math.round(
        (evaluated.requiredVramGb / Math.max(1, evaluated.usableVramGb)) * 100
      )
    )
  );

  return (
    <article
      className={`min-w-0 flex flex-col justify-between rounded-xl border surface-1 p-4 sm:p-5 ${
        isPrimary ? 'border-strong' : 'border-hairline'
      } ${className}`}
    >
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 font-mono text-xs font-bold uppercase tracking-wider ink-primary">
            <Icon
              className="h-4 w-4 shrink-0"
              stroke={accentHex}
              aria-hidden="true"
            />
            <span>{rankLabel}</span>
          </span>
          <FitBadge fitTier={evaluated.fitTier} compact={!isPrimary} />
        </div>

        <div>
          <h3
            className={`font-bold tracking-tight ink-primary ${
              isPrimary ? 'text-lg sm:text-xl' : 'text-base'
            }`}
          >
            {model.short_name}
          </h3>
          <p className="mt-0.5 text-xs ink-muted">{rankSubtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] ink-secondary">
          <span className="rounded border border-hairline surface-2 px-1.5 py-0.5">
            {model.params_label}
          </span>
          <span className="rounded border border-hairline surface-2 px-1.5 py-0.5">
            {model.quantization}
          </span>
          <span className="rounded border border-hairline surface-2 px-1.5 py-0.5">
            {model.license_spdx}
          </span>
          {model.quality.hallucination_rate_pct === 0 && (
            <span className="inline-flex items-center gap-1 rounded border border-[#009E73] surface-2 px-1.5 py-0.5 text-[#009E73]">
              <ShieldCheck className="h-3 w-3 shrink-0" aria-hidden="true" />
              <span>{t.podiumZeroHallucShort}</span>
            </span>
          )}
          {model.think_len_zero_patched && (
            <span className="rounded border border-hairline surface-2 px-1.5 py-0.5">
              THINK_LEN=0
            </span>
          )}
        </div>

        {/* Key Numeric Readouts */}
        <div
          className={`grid gap-2 pt-1 tabular-nums ${
            isPrimary ? 'grid-cols-2 sm:grid-cols-4' : 'grid-cols-2'
          }`}
        >
          <div className="rounded-lg border border-hairline surface-2 p-2">
            <div className="truncate text-[11px] ink-muted">
              {t.podiumDomainScore}
            </div>
            <div className="font-mono text-sm font-bold ink-primary sm:text-base">
              {domainScore.toFixed(1)}
            </div>
          </div>
          <div className="rounded-lg border border-hairline surface-2 p-2">
            <div className="truncate text-[11px] ink-muted">
              {evaluated.measuredTokS !== null
                ? t.podiumDecodeSpeed
                : t.podiumEstRoofline}
            </div>
            <div className="font-mono text-sm font-bold ink-primary sm:text-base">
              {effectiveTokS.toFixed(1)}{' '}
              <span className="text-[11px] font-normal ink-muted">tok/s</span>
            </div>
          </div>
          {isPrimary && (
            <>
              <div className="rounded-lg border border-hairline surface-2 p-2">
                <div className="truncate text-[11px] ink-muted">
                  {t.podiumRouterIndex}
                </div>
                <div className="font-mono text-sm font-bold ink-primary sm:text-base">
                  {compositeScore.toFixed(1)}
                </div>
              </div>
              <div className="rounded-lg border border-hairline surface-2 p-2">
                <div className="truncate text-[11px] ink-muted">
                  {t.podiumScorePerGb}
                </div>
                <div className="font-mono text-sm font-bold ink-primary sm:text-base">
                  {efficiencyRatio.toFixed(1)}
                </div>
              </div>
            </>
          )}
        </div>

        {/* Pure-SVG VRAM Footprint Meter (Zero inline CSS style) */}
        <div className="space-y-1 pt-1">
          <div className="flex flex-wrap items-center justify-between gap-1 font-mono text-xs tabular-nums">
            <span className="inline-flex items-center gap-1 ink-secondary">
              <Gauge className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>{t.podiumRequiredVram}</span>
            </span>
            <span className="font-semibold ink-primary">
              {evaluated.requiredVramGb.toFixed(2)} GB{' '}
              <span className="font-normal ink-muted">
                {fmt(t.podiumUsableSuffix, {
                  usable: evaluated.usableVramGb.toFixed(1),
                })}
              </span>
            </span>
          </div>
          <svg
            viewBox="0 0 100 5"
            preserveAspectRatio="none"
            className="h-2 w-full rounded-full surface-2"
            role="img"
            aria-label={fmt(t.podiumVramMeterAria, { pct: vramRatioPct })}
          >
            <rect
              x="0"
              y="0"
              width={vramRatioPct}
              height="5"
              rx="2.5"
              fill={accentHex}
            />
          </svg>
        </div>
      </div>

      {/* Action Footer */}
      <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-hairline pt-2">
        <button
          type="button"
          onClick={() => onOpenConfig(model.model_id)}
          className="tactile-btn inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-[#0072B2] px-3 py-2 text-xs font-semibold text-white hover:bg-[#005f94]"
        >
          <Terminal className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{t.btnOneClickConfig}</span>
        </button>
        <button
          type="button"
          aria-pressed={inCompare}
          onClick={() => onToggleCompare(model.model_id)}
          className={`tactile-btn inline-flex items-center justify-center gap-1 rounded-lg border px-2.5 py-2 text-xs font-semibold ${
            inCompare
              ? 'border-[#56B4E9] bg-[#082438] text-[#72C8FA]'
              : 'border-hairline surface-2 ink-secondary hover:ink-primary'
          }`}
          aria-label={fmt(
            inCompare ? t.ariaRemoveCompare : t.ariaAddCompare,
            { name: model.short_name }
          )}
        >
          <GitCompare className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{inCompare ? t.btnSelected : t.btnCompare}</span>
        </button>
      </div>
    </article>
  );
}
