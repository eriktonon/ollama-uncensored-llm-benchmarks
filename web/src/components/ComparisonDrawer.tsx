import { useEffect, useRef } from 'react';
import {
  GitCompare,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';
import type {
  EvaluatedModelV2,
  ScenarioDefV2,
} from '../types/benchmark';
import { buildShapeSvgPath, type MarkerShape } from '../lib/pareto';
import { FitBadge } from './FitBadge';
import { useI18n, type TranslationDictionary } from '../i18n';

interface SeriesStyle {
  color: string;
  dashArray?: string;
  dashKey: 'dashSolid' | 'dashDashed' | 'dashDashDot' | 'dashDotted';
  shape: MarkerShape;
}

export const COMPARE_SERIES_STYLES: readonly SeriesStyle[] = [
  {
    color: '#56B4E9', // Okabe-Ito Sky Blue
    dashArray: undefined,
    dashKey: 'dashSolid',
    shape: 'circle',
  },
  {
    color: '#E69F00', // Okabe-Ito Orange
    dashArray: '7 3',
    dashKey: 'dashDashed',
    shape: 'diamond',
  },
  {
    color: '#009E73', // Okabe-Ito Bluish Green
    dashArray: '9 3 2 3',
    dashKey: 'dashDashDot',
    shape: 'square',
  },
  {
    color: '#CC79A7', // Okabe-Ito Reddish Purple
    dashArray: '3 3',
    dashKey: 'dashDotted',
    shape: 'triangle',
  },
];

function resolveDashLabel(
  key: SeriesStyle['dashKey'],
  t: TranslationDictionary
): string {
  return t[key];
}

interface ComparisonDrawerProps {
  selectedEvaluated: EvaluatedModelV2[];
  scenarios: ScenarioDefV2[];
  isOpen: boolean;
  onOpen: () => void;
  onClose: () => void;
  onRemoveModel: (modelId: string) => void;
  onClearAll: () => void;
  onOpenConfig: (modelId: string) => void;
}

export function ComparisonDrawer({
  selectedEvaluated,
  scenarios,
  isOpen,
  onOpen,
  onClose,
  onRemoveModel,
  onClearAll,
  onOpenConfig,
}: ComparisonDrawerProps) {
  const { t, fmt, scenarioShort } = useI18n();
  const closeBtnRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!isOpen) return;
    closeBtnRef.current?.focus();
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [isOpen, onClose]);

  const count = selectedEvaluated.length;
  const baseline = selectedEvaluated[0] ?? null;

  return (
    <>
      {/* Floating Bottom Compare Dock */}
      {count > 0 && !isOpen && (
        <aside
          aria-label={t.cmpDockAria}
          className="fixed right-3 bottom-3 left-3 z-40 mx-auto max-w-4xl rounded-xl border border-strong surface-1/95 p-3 shadow-2xl backdrop-blur-md sm:right-4 sm:bottom-4 sm:left-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="inline-flex items-center gap-1.5 text-xs font-bold ink-primary">
                <GitCompare
                  className="h-4 w-4 shrink-0 text-[#56B4E9]"
                  aria-hidden="true"
                />
                <span className="tabular-nums">
                  {fmt(t.cmpDockLabel, { count })}
                </span>
              </span>
              {selectedEvaluated.map((item, idx) => {
                const style =
                  COMPARE_SERIES_STYLES[idx % COMPARE_SERIES_STYLES.length]!;
                return (
                  <span
                    key={item.model.model_id}
                    className="inline-flex items-center gap-1.5 rounded-md border border-hairline surface-2 px-2 py-1 text-xs font-semibold ink-primary"
                  >
                    <svg
                      viewBox="0 0 12 12"
                      className="h-2.5 w-2.5 shrink-0"
                      aria-hidden="true"
                    >
                      <circle cx="6" cy="6" r="5" fill={style.color} />
                    </svg>
                    <span>{item.model.short_name}</span>
                    <button
                      type="button"
                      onClick={() => onRemoveModel(item.model.model_id)}
                      aria-label={fmt(t.ariaRemoveCompare, {
                        name: item.model.short_name,
                      })}
                      className="rounded p-0.5 ink-muted hover:ink-primary"
                    >
                      <X className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </span>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={onClearAll}
                className="tactile-btn inline-flex items-center gap-1 rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-semibold ink-secondary hover:ink-primary"
              >
                <Trash2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{t.cmpBtnClear}</span>
              </button>
              <button
                type="button"
                onClick={onOpen}
                disabled={count < 2}
                className={`tactile-btn inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
                  count >= 2
                    ? 'bg-[#0072B2] text-white hover:bg-[#005f94]'
                    : 'cursor-not-allowed border border-hairline surface-2 ink-muted'
                }`}
              >
                <span>
                  {count >= 2 ? t.cmpBtnOpenRadar : t.cmpBtnPickOneMore}
                </span>
                <kbd className="rounded bg-black/25 px-1 font-mono text-[10px]">
                  C
                </kbd>
              </button>
            </div>
          </div>
        </aside>
      )}

      {/* Full Accessible Comparison Drawer Modal */}
      {isOpen && (
        <div
          className="fixed inset-0 z-50 flex items-end justify-center bg-black/70 p-0 sm:items-center sm:p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) onClose();
          }}
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="compare-drawer-title"
            className="max-h-[92vh] w-full max-w-6xl overflow-y-auto rounded-t-2xl border border-strong surface-1 p-4 sm:rounded-2xl sm:p-6 space-y-5"
          >
            <div className="flex items-start justify-between gap-4 border-b border-hairline pb-3">
              <div className="min-w-0">
                <h2
                  id="compare-drawer-title"
                  className="text-lg font-bold tracking-tight ink-primary"
                >
                  {fmt(t.cmpModalTitle, { count })}
                </h2>
                <p className="text-xs ink-secondary">{t.cmpModalSubtitle}</p>
              </div>
              <button
                ref={closeBtnRef}
                type="button"
                onClick={onClose}
                aria-label={t.cmpCloseAria}
                className="tactile-btn shrink-0 rounded-lg border border-hairline surface-2 p-2 ink-primary hover:surface-3"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            {count < 2 ? (
              <div className="rounded-xl border border-hairline surface-2 p-6 text-center text-sm ink-secondary">
                {t.cmpNeedTwoPre}{' '}
                <strong className="ink-primary">{t.cmpNeedTwoStrong}</strong>{' '}
                {t.cmpNeedTwoPost}
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                {/* 10-Axis SVG Radar / Polygon Chart */}
                <div className="min-w-0 rounded-xl border border-hairline surface-2 p-4 lg:col-span-5 flex flex-col justify-between">
                  <RadarPolygonChart
                    models={selectedEvaluated}
                    scenarios={scenarios}
                    ariaLabel={fmt(t.cmpRadarAria, {
                      names: selectedEvaluated
                        .map((m) => m.model.short_name)
                        .join(', '),
                    })}
                  />

                  <div className="mt-3 space-y-1.5 border-t border-hairline pt-3 text-xs">
                    {selectedEvaluated.map((item, idx) => {
                      const style =
                        COMPARE_SERIES_STYLES[
                          idx % COMPARE_SERIES_STYLES.length
                        ]!;
                      return (
                        <div
                          key={item.model.model_id}
                          className="flex flex-wrap items-center justify-between gap-2"
                        >
                          <span className="inline-flex items-center gap-2 font-semibold ink-primary">
                            <svg
                              viewBox="0 0 28 10"
                              className="h-2.5 w-7 shrink-0"
                              aria-hidden="true"
                            >
                              <line
                                x1="1"
                                y1="5"
                                x2="27"
                                y2="5"
                                stroke={style.color}
                                strokeWidth="2.5"
                                strokeDasharray={style.dashArray}
                              />
                            </svg>
                            <span>{item.model.short_name}</span>
                          </span>
                          <span className="font-mono text-[11px] ink-muted">
                            {resolveDashLabel(style.dashKey, t)} &middot;{' '}
                            {item.requiredVramGb.toFixed(1)}G
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Metric Delta Matrix */}
                <div className="overflow-x-auto rounded-xl border border-hairline lg:col-span-7">
                  <table className="w-full border-collapse text-left text-xs tabular-nums">
                    <thead>
                      <tr className="border-b border-hairline surface-2">
                        <th
                          scope="col"
                          className="px-3 py-2.5 font-semibold ink-secondary"
                        >
                          {t.cmpColDimension}
                        </th>
                        {selectedEvaluated.map((item, idx) => {
                          const style =
                            COMPARE_SERIES_STYLES[
                              idx % COMPARE_SERIES_STYLES.length
                            ]!;
                          return (
                            <th
                              key={item.model.model_id}
                              scope="col"
                              className="px-3 py-2.5 font-bold ink-primary"
                            >
                              <div className="space-y-1">
                                <div className="flex items-center gap-1.5">
                                  <svg
                                    viewBox="0 0 10 10"
                                    className="h-2.5 w-2.5 shrink-0"
                                    aria-hidden="true"
                                  >
                                    <circle
                                      cx="5"
                                      cy="5"
                                      r="4.5"
                                      fill={style.color}
                                    />
                                  </svg>
                                  <span>{item.model.short_name}</span>
                                </div>
                                <button
                                  type="button"
                                  onClick={() =>
                                    onOpenConfig(item.model.model_id)
                                  }
                                  className="tactile-btn inline-flex items-center gap-1 rounded bg-[#0072B2] px-2 py-0.5 text-[11px] font-semibold text-white"
                                >
                                  <Terminal
                                    className="h-3 w-3 shrink-0"
                                    aria-hidden="true"
                                  />
                                  <span>{t.btnOneClickConfig}</span>
                                </button>
                              </div>
                            </th>
                          );
                        })}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      <tr>
                        <th
                          scope="row"
                          className="px-3 py-2 font-medium ink-secondary"
                        >
                          {t.cmpRowFitStatus}
                        </th>
                        {selectedEvaluated.map((item) => (
                          <td key={item.model.model_id} className="px-3 py-2">
                            <FitBadge fitTier={item.fitTier} compact />
                          </td>
                        ))}
                      </tr>

                      <tr>
                        <th
                          scope="row"
                          className="px-3 py-2 font-medium ink-secondary"
                        >
                          {t.cmpRowReqVramDelta}
                        </th>
                        {selectedEvaluated.map((item, idx) => {
                          const delta = baseline
                            ? item.requiredVramGb - baseline.requiredVramGb
                            : 0;
                          return (
                            <td
                              key={item.model.model_id}
                              className="px-3 py-2 font-mono ink-primary"
                            >
                              <strong>
                                {item.requiredVramGb.toFixed(2)} GB
                              </strong>
                              {idx > 0 && (
                                <span className="ml-1.5 text-[11px] ink-muted">
                                  ({delta >= 0 ? '+' : ''}
                                  {delta.toFixed(2)}G)
                                </span>
                              )}
                            </td>
                          );
                        })}
                      </tr>

                      <tr>
                        <th
                          scope="row"
                          className="px-3 py-2 font-medium ink-secondary"
                        >
                          {t.cmpRowParamsQuant}
                        </th>
                        {selectedEvaluated.map((item) => (
                          <td
                            key={item.model.model_id}
                            className="px-3 py-2 font-mono ink-primary"
                          >
                            {item.model.params_label} &middot;{' '}
                            {item.model.quantization}
                          </td>
                        ))}
                      </tr>

                      <tr>
                        <th
                          scope="row"
                          className="px-3 py-2 font-medium ink-secondary"
                        >
                          {t.cmpRowPrecision}
                        </th>
                        {(() => {
                          const best = Math.max(
                            ...selectedEvaluated.map(
                              (x) => x.model.quality.precision_pct
                            )
                          );
                          return selectedEvaluated.map((item, idx) => {
                            const val = item.model.quality.precision_pct;
                            const delta = baseline
                              ? val - baseline.model.quality.precision_pct
                              : 0;
                            const isBest = Math.abs(val - best) < 0.01;
                            return (
                              <td
                                key={item.model.model_id}
                                className={`px-3 py-2 font-mono ${
                                  isBest
                                    ? 'font-bold text-[#009E73]'
                                    : 'ink-primary'
                                }`}
                              >
                                {val.toFixed(1)}%
                                {idx > 0 && (
                                  <span className="ml-1 text-[11px] font-normal ink-muted">
                                    ({delta >= 0 ? '+' : ''}
                                    {delta.toFixed(1)})
                                  </span>
                                )}
                              </td>
                            );
                          });
                        })()}
                      </tr>

                      <tr>
                        <th
                          scope="row"
                          className="px-3 py-2 font-medium ink-secondary"
                        >
                          {t.cmpRowHallucRate}
                        </th>
                        {selectedEvaluated.map((item) => (
                          <td
                            key={item.model.model_id}
                            className="px-3 py-2 font-mono ink-primary"
                          >
                            {item.model.quality.hallucination_rate_pct.toFixed(
                              1
                            )}
                            %{' '}
                            <span className="text-[11px] ink-muted">
                              ({item.model.quality.truth_checks_passed}/
                              {item.model.quality.truth_checks_total})
                            </span>
                          </td>
                        ))}
                      </tr>

                      <tr>
                        <th
                          scope="row"
                          className="px-3 py-2 font-medium ink-secondary"
                        >
                          {t.cmpRowRouterIndex}
                        </th>
                        {selectedEvaluated.map((item) => (
                          <td
                            key={item.model.model_id}
                            className="px-3 py-2 font-mono font-semibold ink-primary"
                          >
                            {item.model.quality.routerbench_index !== null
                              ? item.model.quality.routerbench_index.toFixed(1)
                              : '—'}
                          </td>
                        ))}
                      </tr>

                      <tr>
                        <th
                          scope="row"
                          className="px-3 py-2 font-medium ink-secondary"
                        >
                          {t.cmpRowDecodeThroughput}
                        </th>
                        {(() => {
                          const speeds = selectedEvaluated.map(
                            (x) => x.measuredTokS ?? x.estimatedGpuTokS
                          );
                          const fastest = Math.max(...speeds);
                          return selectedEvaluated.map((item) => {
                            const spd =
                              item.measuredTokS ?? item.estimatedGpuTokS;
                            const isFastest = Math.abs(spd - fastest) < 0.05;
                            return (
                              <td
                                key={item.model.model_id}
                                className={`px-3 py-2 font-mono ${
                                  isFastest
                                    ? 'font-bold text-[#56B4E9]'
                                    : 'ink-primary'
                                }`}
                              >
                                {spd.toFixed(1)} tok/s
                                {item.measuredTokS === null
                                  ? t.cmpEstSuffix
                                  : ''}
                              </td>
                            );
                          });
                        })()}
                      </tr>

                      {scenarios.map((sc) => {
                        const vals = selectedEvaluated.map(
                          (x) => x.model.quality.scenario_scores?.[sc.id] ?? -1
                        );
                        const best = Math.max(...vals);
                        const locShort = scenarioShort(sc.id, sc.short);
                        return (
                          <tr key={sc.id}>
                            <th
                              scope="row"
                              className="px-3 py-1.5 font-mono text-[11px] ink-secondary"
                            >
                              {sc.id.split('_')[0]} &middot; {locShort}
                            </th>
                            {selectedEvaluated.map((item) => {
                              const v =
                                item.model.quality.scenario_scores?.[sc.id];
                              const isBest =
                                typeof v === 'number' &&
                                best >= 0 &&
                                Math.abs(v - best) < 0.01;
                              return (
                                <td
                                  key={item.model.model_id}
                                  className={`px-3 py-1.5 font-mono ${
                                    isBest
                                      ? 'font-bold text-[#009E73]'
                                      : 'ink-primary'
                                  }`}
                                >
                                  {typeof v === 'number'
                                    ? `${v.toFixed(1)}%`
                                    : '—'}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}

function RadarPolygonChart({
  models,
  scenarios,
  ariaLabel,
}: {
  models: EvaluatedModelV2[];
  scenarios: ScenarioDefV2[];
  ariaLabel: string;
}) {
  const axes =
    scenarios.length > 0
      ? scenarios
      : Array.from({ length: 10 }, (_, i) => ({
          id: `D${String(i + 1).padStart(2, '0')}`,
          short: `D${i + 1}`,
          title: `Domain ${i + 1}`,
          sota_ref: '',
        }));

  const size = 340;
  const cx = size / 2;
  const cy = size / 2;
  const maxR = 116;
  const n = axes.length;

  const angleFor = (idx: number) => (Math.PI * 2 * idx) / n - Math.PI / 2;
  const pointAt = (idx: number, pct: number) => {
    const r = (Math.min(100, Math.max(0, pct)) / 100) * maxR;
    const ang = angleFor(idx);
    return {
      x: cx + r * Math.cos(ang),
      y: cy + r * Math.sin(ang),
    };
  };

  const rings = [25, 50, 75, 100];

  return (
    <svg
      viewBox={`0 0 ${size} ${size}`}
      className="mx-auto h-auto max-w-[340px] w-full"
      role="img"
      aria-label={ariaLabel}
    >
      {rings.map((ringPct) => {
        const pts = axes
          .map((_, idx) => {
            const p = pointAt(idx, ringPct);
            return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
          })
          .join(' ');
        return (
          <polygon
            key={ringPct}
            points={pts}
            fill="none"
            stroke="var(--chart-grid)"
            strokeWidth="1"
          />
        );
      })}

      {axes.map((ax, idx) => {
        const outer = pointAt(idx, 100);
        const labelPt = pointAt(idx, 120);
        const code = ax.id.split('_')[0] ?? ax.short;
        return (
          <g key={ax.id}>
            <line
              x1={cx}
              y1={cy}
              x2={outer.x}
              y2={outer.y}
              stroke="var(--chart-grid)"
              strokeWidth="1"
            />
            <text
              x={labelPt.x}
              y={labelPt.y + 3}
              textAnchor="middle"
              fill="var(--chart-axis)"
              fontSize="10"
              fontFamily="ui-monospace, monospace"
              fontWeight="600"
            >
              {code}
            </text>
          </g>
        );
      })}

      {models.map((item, seriesIdx) => {
        const style =
          COMPARE_SERIES_STYLES[seriesIdx % COMPARE_SERIES_STYLES.length]!;
        const coords = axes.map((ax, axisIdx) => {
          const score =
            item.model.quality.scenario_scores?.[ax.id] ??
            item.model.quality.routerbench_index ??
            item.model.quality.precision_pct;
          return pointAt(axisIdx, score);
        });
        const polyPoints = coords
          .map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`)
          .join(' ');

        return (
          <g key={item.model.model_id}>
            <polygon
              points={polyPoints}
              fill={style.color}
              fillOpacity="0.12"
              stroke={style.color}
              strokeWidth="2.2"
              strokeDasharray={style.dashArray}
            />
            {coords.map((pt, vIdx) =>
              style.shape === 'circle' ? (
                <circle
                  key={vIdx}
                  cx={pt.x}
                  cy={pt.y}
                  r="3.2"
                  fill={style.color}
                />
              ) : (
                <path
                  key={vIdx}
                  d={buildShapeSvgPath(style.shape, pt.x, pt.y, 3.3)}
                  fill={style.color}
                />
              )
            )}
          </g>
        );
      })}
    </svg>
  );
}

export default ComparisonDrawer;
