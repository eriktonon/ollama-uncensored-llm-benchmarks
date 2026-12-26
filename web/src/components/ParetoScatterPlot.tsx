import { useState } from 'react';
import {
  GitCompare,
  ShieldAlert,
  Terminal,
  TrendingUp,
} from 'lucide-react';
import type { EvaluatedModelV2, HardwareTier } from '../types/benchmark';
import {
  buildParetoDataset,
  buildParetoStepSvgPath,
  buildShapeSvgPath,
  TIER_VISUAL_MAP,
  type MarkerShape,
  type ParetoNode,
  type ParetoYMetric,
} from '../lib/pareto';
import { FitBadge } from './FitBadge';

interface ParetoScatterPlotProps {
  evaluatedModels: EvaluatedModelV2[];
  usableVramGb: number;
  includeOffloadRuns: boolean;
  onToggleIncludeOffloadRuns: (include: boolean) => void;
  compareList: string[];
  onToggleCompare: (modelId: string) => void;
  onOpenConfig: (modelId: string) => void;
}

const SVG_WIDTH = 920;
const SVG_HEIGHT = 420;
const PAD_LEFT = 62;
const PAD_RIGHT = 32;
const PAD_TOP = 28;
const PAD_BOTTOM = 48;
const PLOT_W = SVG_WIDTH - PAD_LEFT - PAD_RIGHT;
const PLOT_H = SVG_HEIGHT - PAD_TOP - PAD_BOTTOM;

const LEGEND_TIERS: readonly HardwareTier[] = [
  'tier_entry_8g_15g',
  'tier_consumer_16g',
  'tier_prosumer_24g_32g',
  'tier_unified_apu',
  'tier_dc_40g_48g',
  'tier_dc_80g_96g',
];

function LegendMarker({
  shape,
  color,
}: {
  shape: MarkerShape;
  color: string;
}) {
  return (
    <svg
      viewBox="0 0 16 16"
      className="h-3.5 w-3.5 shrink-0"
      aria-hidden="true"
    >
      {shape === 'circle' ? (
        <circle cx="8" cy="8" r="5.5" fill={color} />
      ) : (
        <path d={buildShapeSvgPath(shape, 8, 8, 5.2)} fill={color} />
      )}
    </svg>
  );
}

export function ParetoScatterPlot({
  evaluatedModels,
  usableVramGb,
  includeOffloadRuns,
  onToggleIncludeOffloadRuns,
  compareList,
  onToggleCompare,
  onOpenConfig,
}: ParetoScatterPlotProps) {
  const [yMetric, setYMetric] = useState<ParetoYMetric>('routerbench');
  const [activeNodeId, setActiveNodeId] = useState<string | null>(null);

  const { nodes, frontier, quarantinedCount } = buildParetoDataset(
    evaluatedModels,
    yMetric,
    includeOffloadRuns
  );

  // Fallback gracefully to precision if dataset has zero RouterBench-indexed models
  const effectiveDataset =
    nodes.length === 0 && yMetric === 'routerbench'
      ? buildParetoDataset(evaluatedModels, 'precision', includeOffloadRuns)
      : { nodes, frontier, quarantinedCount };

  const activeNodes = effectiveDataset.nodes;
  const activeFrontier = effectiveDataset.frontier;

  const maxDataVram = activeNodes.reduce(
    (acc, n) => Math.max(acc, n.xVramGb),
    usableVramGb
  );
  const xMax = Math.max(16, Math.ceil(Math.min(160, maxDataVram * 1.08) / 8) * 8);
  const minDataY = activeNodes.reduce(
    (acc, n) => Math.min(acc, n.yValue),
    100
  );
  const yMin = Math.max(0, Math.floor((Math.min(50, minDataY) - 5) / 10) * 10);
  const yMax = 102;

  const scaleX = (vram: number): number => {
    const clamped = Math.min(xMax, Math.max(0, vram));
    return PAD_LEFT + (clamped / xMax) * PLOT_W;
  };

  const scaleY = (val: number): number => {
    const clamped = Math.min(yMax, Math.max(yMin, val));
    const norm = (clamped - yMin) / Math.max(1, yMax - yMin);
    return PAD_TOP + PLOT_H - norm * PLOT_H;
  };

  const frontierPx = activeFrontier.map((f) => ({
    x: scaleX(f.xVramGb),
    y: scaleY(f.yValue),
  }));
  const stepPathD = buildParetoStepSvgPath(frontierPx);

  const ceilingX = scaleX(usableVramGb);
  const ceilingInBounds = usableVramGb <= xMax;

  const xTickCount = 6;
  const xTicks = Array.from({ length: xTickCount + 1 }, (_, idx) =>
    Math.round((xMax / xTickCount) * idx)
  );
  const yTicks = [yMin, yMin + 15, yMin + 30, 85, 95, 100].filter(
    (v, idx, arr) => v >= yMin && v <= 100 && arr.indexOf(v) === idx
  );

  const inspectedNode: ParetoNode | null =
    activeNodes.find((n) => n.modelId === activeNodeId) ??
    activeFrontier[activeFrontier.length - 1] ??
    activeNodes[0] ??
    null;

  return (
    <section
      id="pareto-frontier"
      aria-labelledby="pareto-heading"
      className="rounded-xl border border-hairline surface-1 p-4 sm:p-5 space-y-4"
    >
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <TrendingUp className="h-4 w-4 text-[#009E73]" aria-hidden="true" />
            <h2
              id="pareto-heading"
              className="text-base font-bold tracking-tight ink-primary sm:text-lg"
            >
              Pareto Frontier: Required VRAM vs. Quality &amp; Decode Speed
            </h2>
          </div>
          <p className="mt-0.5 text-xs ink-secondary">
            Bubble radius scales by <code className="font-mono">&radic;(tok/s)</code>;
            outer halo marks <strong className="ink-primary">0.0% Hallucination</strong>;
            shapes encode hardware tier. Use <kbd className="rounded border border-hairline surface-2 px-1 font-mono text-[11px]">Tab</kbd> to inspect nodes via keyboard.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {/* Y-Axis Metric Toggle */}
          <div
            role="group"
            aria-label="Pareto Y-axis quality metric"
            className="inline-flex rounded-lg border border-hairline surface-2 p-1 text-xs font-semibold"
          >
            <button
              type="button"
              aria-pressed={yMetric === 'routerbench'}
              onClick={() => setYMetric('routerbench')}
              className={`tactile-btn rounded-md px-2.5 py-1 ${
                yMetric === 'routerbench'
                  ? 'bg-[#0072B2] text-white'
                  : 'ink-secondary hover:ink-primary'
              }`}
            >
              RouterBench Index
            </button>
            <button
              type="button"
              aria-pressed={yMetric === 'precision'}
              onClick={() => setYMetric('precision')}
              className={`tactile-btn rounded-md px-2.5 py-1 ${
                yMetric === 'precision'
                  ? 'bg-[#0072B2] text-white'
                  : 'ink-secondary hover:ink-primary'
              }`}
            >
              Precision (%)
            </button>
          </div>

          {/* AD-2 Quarantine Checkbox */}
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-hairline surface-2 px-3 py-1.5 text-xs font-semibold ink-primary">
            <input
              type="checkbox"
              checked={includeOffloadRuns}
              onChange={(e) => onToggleIncludeOffloadRuns(e.target.checked)}
              className="h-3.5 w-3.5 rounded accent-[#D55E00]"
            />
            <ShieldAlert className="h-3.5 w-3.5 text-[#E69F00]" aria-hidden="true" />
            <span>Include PCIe CPU-Offload Runs</span>
            <span className="rounded surface-1 px-1.5 py-0.5 font-mono text-[11px] ink-muted tabular-nums">
              {effectiveDataset.quarantinedCount} quarantined
            </span>
          </label>
        </div>
      </div>

      {/* Hardware Tier Shape + Color Legend */}
      <div
        aria-label="Hardware tier marker shape legend"
        className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs ink-secondary"
      >
        {LEGEND_TIERS.map((tier) => {
          const spec = TIER_VISUAL_MAP[tier];
          return (
            <span key={tier} className="inline-flex items-center gap-1.5">
              <LegendMarker shape={spec.shape} color={spec.color} />
              <span>{spec.label}</span>
            </span>
          );
        })}
        <span className="inline-flex items-center gap-1.5">
          <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" aria-hidden="true">
            <circle
              cx="8"
              cy="8"
              r="6.2"
              fill="none"
              stroke="#009E73"
              strokeWidth="1.5"
            />
            <circle cx="8" cy="8" r="3.4" fill="#009E73" />
          </svg>
          <span>Double Ring = 0.0% Hallucination</span>
        </span>
      </div>

      {/* Accessible Custom SVG Scatter Plot */}
      <div className="overflow-x-auto rounded-lg border border-hairline surface-canvas p-2">
        <svg
          viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
          className="h-auto min-w-[660px] w-full"
          role="group"
          aria-label={`Pareto Frontier Scatter Plot comparing Required VRAM in gigabytes against ${
            yMetric === 'routerbench' ? 'RouterBench Index' : 'Precision percentage'
          }`}
        >
          {/* Shaded GPU VRAM Ceiling Curtain (x > usableVramGb) */}
          {ceilingInBounds && ceilingX < PAD_LEFT + PLOT_W && (
            <rect
              x={ceilingX}
              y={PAD_TOP}
              width={PAD_LEFT + PLOT_W - ceilingX}
              height={PLOT_H}
              fill="var(--chart-curtain)"
            />
          )}

          {/* Horizontal Grid Lines & Y Ticks */}
          {yTicks.map((tickVal) => {
            const py = scaleY(tickVal);
            return (
              <g key={`y-${tickVal}`}>
                <line
                  x1={PAD_LEFT}
                  y1={py}
                  x2={PAD_LEFT + PLOT_W}
                  y2={py}
                  stroke="var(--chart-grid)"
                  strokeWidth="1"
                />
                <text
                  x={PAD_LEFT - 10}
                  y={py + 4}
                  textAnchor="end"
                  fill="var(--chart-axis)"
                  fontSize="11"
                  fontFamily="ui-monospace, monospace"
                >
                  {tickVal}%
                </text>
              </g>
            );
          })}

          {/* Vertical Grid Lines & X Ticks */}
          {xTicks.map((tickGb) => {
            const px = scaleX(tickGb);
            return (
              <g key={`x-${tickGb}`}>
                <line
                  x1={px}
                  y1={PAD_TOP}
                  x2={px}
                  y2={PAD_TOP + PLOT_H}
                  stroke="var(--chart-grid)"
                  strokeWidth="1"
                />
                <text
                  x={px}
                  y={PAD_TOP + PLOT_H + 18}
                  textAnchor="middle"
                  fill="var(--chart-axis)"
                  fontSize="11"
                  fontFamily="ui-monospace, monospace"
                >
                  {tickGb}G
                </text>
              </g>
            );
          })}

          {/* Axis Titles */}
          <text
            x={PAD_LEFT + PLOT_W / 2}
            y={SVG_HEIGHT - 8}
            textAnchor="middle"
            fill="var(--chart-axis)"
            fontSize="12"
            fontWeight="600"
          >
            Required GPU VRAM + KV-Cache Overhead (GB)
          </text>
          <text
            x={16}
            y={PAD_TOP + PLOT_H / 2}
            textAnchor="middle"
            fill="var(--chart-axis)"
            fontSize="12"
            fontWeight="600"
            transform={`rotate(-90 16 ${PAD_TOP + PLOT_H / 2})`}
          >
            {yMetric === 'routerbench' ? 'RouterBench Score' : 'Precision (%)'}
          </text>

          {/* Vertical GPU Usable VRAM Ceiling Threshold */}
          {ceilingInBounds && (
            <g>
              <line
                x1={ceilingX}
                y1={PAD_TOP}
                x2={ceilingX}
                y2={PAD_TOP + PLOT_H}
                stroke="var(--chart-ceiling)"
                strokeWidth="2"
                strokeDasharray="6 4"
              />
              <text
                x={Math.min(PAD_LEFT + PLOT_W - 6, ceilingX + 6)}
                y={PAD_TOP + 14}
                textAnchor={ceilingX > PAD_LEFT + PLOT_W - 150 ? 'end' : 'start'}
                fill="var(--chart-ceiling)"
                fontSize="11"
                fontWeight="700"
                fontFamily="ui-monospace, monospace"
              >
                Usable Ceiling ({usableVramGb.toFixed(1)} GB)
              </text>
            </g>
          )}

          {/* Pareto Step Frontier Curve */}
          {stepPathD && (
            <path
              d={stepPathD}
              fill="none"
              stroke="var(--chart-pareto)"
              strokeWidth="2.25"
              strokeDasharray="5 3"
            />
          )}

          {/* Data Nodes */}
          {activeNodes.map((node) => {
            const cx = scaleX(node.xVramGb);
            const cy = scaleY(node.yValue);
            const r = node.radiusPx;
            const isSelected = inspectedNode?.modelId === node.modelId;
            const ariaDesc = `${node.shortName}: ${node.xVramGb.toFixed(2)} GB required VRAM, ${node.yValue.toFixed(1)}% ${
              yMetric === 'routerbench' ? 'RouterBench' : 'Precision'
            }, ${node.decodeTokS.toFixed(1)} tokens per second, ${
              TIER_VISUAL_MAP[node.hwTier].label
            }${node.isParetoOptimal ? ', Pareto Frontier Leader' : ''}${
              node.zeroHallucination ? ', 0% Hallucination' : ''
            }${node.isQuarantinedOffload ? ', Quarantined PCIe CPU-Offload run' : ''}`;

            return (
              <g
                key={node.modelId}
                role="button"
                tabIndex={0}
                aria-label={ariaDesc}
                onFocus={() => setActiveNodeId(node.modelId)}
                onMouseEnter={() => setActiveNodeId(node.modelId)}
                onClick={() => onOpenConfig(node.modelId)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onOpenConfig(node.modelId);
                  } else if (e.key === 'Escape') {
                    setActiveNodeId(null);
                  }
                }}
                className="cursor-pointer"
              >
                {/* Selection Focus Halo */}
                {isSelected && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r + 7}
                    fill="none"
                    stroke="var(--focus-ring)"
                    strokeWidth="2"
                  />
                )}

                {/* Double Ring for 0.0% Hallucination */}
                {node.zeroHallucination && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r + 3.4}
                    fill="none"
                    stroke={node.color}
                    strokeWidth="1.6"
                    opacity="0.95"
                  />
                )}

                {/* Core Okabe-Ito Hardware Tier Shape */}
                {node.shape === 'circle' ? (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill={node.color}
                    fillOpacity={node.isQuarantinedOffload ? '0.35' : '0.86'}
                    stroke="var(--ink-primary)"
                    strokeWidth={node.isParetoOptimal ? '1.8' : '0.9'}
                    strokeDasharray={node.isQuarantinedOffload ? '3 2' : undefined}
                  />
                ) : (
                  <path
                    d={buildShapeSvgPath(node.shape, cx, cy, r)}
                    fill={node.color}
                    fillOpacity={node.isQuarantinedOffload ? '0.35' : '0.86'}
                    stroke="var(--ink-primary)"
                    strokeWidth={node.isParetoOptimal ? '1.8' : '0.9'}
                    strokeDasharray={node.isQuarantinedOffload ? '3 2' : undefined}
                  />
                )}

                {/* Callout label on Pareto Frontier leaders */}
                {node.isParetoOptimal && (
                  <text
                    x={Math.min(PAD_LEFT + PLOT_W - 8, cx + r + 5)}
                    y={Math.max(PAD_TOP + 12, cy - 4)}
                    fill="var(--ink-primary)"
                    fontSize="10.5"
                    fontWeight="600"
                  >
                    {node.shortName}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Live Accessible Inspected Node Readout Strip */}
      {inspectedNode && (
        <div
          role="region"
          aria-live="polite"
          aria-label="Inspected scatter plot model details"
          className="flex flex-col gap-3 rounded-lg border border-hairline surface-2 p-3 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-bold ink-primary">
                {inspectedNode.shortName}
              </span>
              <FitBadge fitTier={inspectedNode.evaluated.fitTier} compact />
              {inspectedNode.isParetoOptimal && (
                <span className="rounded border border-[#009E73] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[#009E73]">
                  Pareto Optimal
                </span>
              )}
              {inspectedNode.isQuarantinedOffload && (
                <span className="rounded border border-[#D55E00] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[#D55E00]">
                  PCIe CPU-Offload (Quarantined)
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-3 font-mono text-xs ink-secondary tabular-nums">
              <span>
                VRAM: <strong className="ink-primary">{inspectedNode.xVramGb.toFixed(2)} GB</strong>
              </span>
              <span>
                {yMetric === 'routerbench' ? 'RouterBench' : 'Precision'}:{' '}
                <strong className="ink-primary">{inspectedNode.yValue.toFixed(1)}%</strong>
              </span>
              <span>
                Speed: <strong className="ink-primary">{inspectedNode.decodeTokS.toFixed(1)} tok/s</strong>
              </span>
              <span>
                Tier: <strong className="ink-primary">{TIER_VISUAL_MAP[inspectedNode.hwTier].label}</strong>
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onOpenConfig(inspectedNode.modelId)}
              className="tactile-btn inline-flex items-center gap-1.5 rounded-lg bg-[#0072B2] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#005f94]"
            >
              <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
              <span>1-Click Config</span>
            </button>
            <button
              type="button"
              aria-pressed={compareList.includes(inspectedNode.modelId)}
              onClick={() => onToggleCompare(inspectedNode.modelId)}
              className="tactile-btn inline-flex items-center gap-1.5 rounded-lg border border-hairline surface-1 px-3 py-1.5 text-xs font-semibold ink-primary hover:surface-3"
            >
              <GitCompare className="h-3.5 w-3.5" aria-hidden="true" />
              <span>
                {compareList.includes(inspectedNode.modelId)
                  ? 'In Compare'
                  : 'Compare'}
              </span>
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
