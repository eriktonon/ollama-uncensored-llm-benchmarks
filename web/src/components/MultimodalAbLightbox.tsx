import { useEffect, useRef, useState } from 'react';
import { Check, Copy, Grid, Search, X } from 'lucide-react';
import type {
  MultimodalEngineV2,
  MultimodalRenderV2,
} from '../types/benchmark';
import { resolveBaseAsset } from '../lib/assets';
import { useI18n } from '../i18n';

export interface MultimodalAbLightboxProps {
  engines: MultimodalEngineV2[];
  promptIds: string[];
  selectedPromptId: string;
  onSelectPromptId: (id: string) => void;
  engineA: MultimodalEngineV2;
  engineB: MultimodalEngineV2;
  onSelectEngineA: (id: string) => void;
  onSelectEngineB: (id: string) => void;
  renderA: MultimodalRenderV2;
  renderB: MultimodalRenderV2;
  splitPct: number;
  onChangeSplitPct: (pct: number) => void;
  loupeEnabled: boolean;
  onToggleLoupe: () => void;
  checkerboard: boolean;
  onToggleCheckerboard: () => void;
  focusCoords: { x: number; y: number };
  onChangeFocusCoords: (coords: { x: number; y: number }) => void;
  brokenAssets: Record<string, boolean>;
  onMarkBroken: (assetPath: string) => void;
  copiedPrompt: boolean;
  onCopyPromptSeed: () => void;
  onClose: () => void;
}

export default function MultimodalAbLightbox({
  engines,
  promptIds,
  selectedPromptId,
  onSelectPromptId,
  engineA,
  engineB,
  onSelectEngineA,
  onSelectEngineB,
  renderA,
  renderB,
  splitPct,
  onChangeSplitPct,
  loupeEnabled,
  onToggleLoupe,
  checkerboard,
  onToggleCheckerboard,
  focusCoords,
  onChangeFocusCoords,
  brokenAssets,
  onMarkBroken,
  copiedPrompt,
  onCopyPromptSeed,
  onClose,
}: MultimodalAbLightboxProps) {
  const { locale, t, fmt } = useI18n();
  const englishPartLang = locale !== 'en' ? 'en' : undefined;
  const closeRef = useRef<HTMLButtonElement>(null);
  const svgCanvasRef = useRef<SVGSVGElement>(null);
  const [draggingSplit, setDraggingSplit] = useState(false);

  useEffect(() => {
    closeRef.current?.focus();
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowLeft') {
        onChangeSplitPct(Math.max(0, splitPct - 4));
      } else if (e.key === 'ArrowRight') {
        onChangeSplitPct(Math.min(100, splitPct + 4));
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [onClose, onChangeSplitPct, splitPct]);

  const srcA = resolveBaseAsset(renderA.asset_path);
  const srcB = resolveBaseAsset(renderB.asset_path);
  const brokenA = Boolean(brokenAssets[renderA.asset_path]);
  const brokenB = Boolean(brokenAssets[renderB.asset_path]);

  useEffect(() => {
    let active = true;
    const imgA = new Image();
    imgA.onerror = () => {
      if (active) onMarkBroken(renderA.asset_path);
    };
    imgA.src = srcA;

    const imgB = new Image();
    imgB.onerror = () => {
      if (active) onMarkBroken(renderB.asset_path);
    };
    imgB.src = srcB;
    return () => {
      active = false;
    };
  }, [srcA, srcB, renderA.asset_path, renderB.asset_path, onMarkBroken]);

  const updatePointerCoordinates = (
    clientX: number,
    clientY: number,
    updateSplit: boolean
  ) => {
    const svg = svgCanvasRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const relX = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    const relY = Math.min(1, Math.max(0, (clientY - rect.top) / rect.height));

    onChangeFocusCoords({
      x: Math.round(relX * 1024),
      y: Math.round(relY * 1024),
    });

    if (updateSplit) {
      onChangeSplitPct(Math.round(relX * 100));
    }
  };

  const splitPx = Number(((splitPct / 100) * 1024).toFixed(1));
  const loupeWindow = 409.6;
  const loupeHalf = loupeWindow / 2;
  const cropX = Math.min(
    1024 - loupeWindow,
    Math.max(0, focusCoords.x - loupeHalf)
  );
  const cropY = Math.min(
    1024 - loupeWindow,
    Math.max(0, focusCoords.y - loupeHalf)
  );

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-3 sm:p-5"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="multimodal-lightbox-title"
        className="max-h-[94vh] w-full max-w-6xl overflow-y-auto rounded-2xl border border-strong surface-1 p-4 sm:p-6 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3">
          <div className="min-w-0">
            <h2
              id="multimodal-lightbox-title"
              className="text-base font-bold tracking-tight ink-primary sm:text-lg"
            >
              {t.lbxTitle}
            </h2>
            <p className="text-xs ink-secondary">
              {t.lbxPromptMeta}{' '}
              <strong className="font-mono ink-primary">{renderA.id}</strong>{' '}
              &middot; <span lang={englishPartLang}>{renderA.domain}</span>{' '}
              &middot; {t.lbxSeedMeta}{' '}
              <code className="font-mono">{renderA.seed}</code>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              aria-pressed={loupeEnabled}
              onClick={onToggleLoupe}
              className={`tactile-btn inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                loupeEnabled
                  ? 'border-[#56B4E9] bg-[#0072B2] text-white'
                  : 'border-hairline surface-2 ink-secondary hover:ink-primary'
              }`}
            >
              <Search className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>{t.lbxSyncLoupeBtn}</span>
            </button>

            <button
              type="button"
              aria-pressed={checkerboard}
              onClick={onToggleCheckerboard}
              className={`tactile-btn inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                checkerboard
                  ? 'border-[#009E73] bg-[#009E73] text-white'
                  : 'border-hairline surface-2 ink-secondary hover:ink-primary'
              }`}
            >
              <Grid className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>{t.lbxCheckerBtn}</span>
            </button>

            <button
              type="button"
              onClick={onCopyPromptSeed}
              className="tactile-btn inline-flex items-center gap-1.5 rounded-lg border border-hairline surface-2 px-3 py-1.5 text-xs font-semibold ink-primary hover:surface-3"
            >
              {copiedPrompt ? (
                <>
                  <Check
                    className="h-3.5 w-3.5 shrink-0 text-[#009E73]"
                    aria-hidden="true"
                  />
                  <span>{t.lbxCopiedSeedBtn}</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{t.lbxCopyPromptBtn}</span>
                </>
              )}
            </button>

            <button
              ref={closeRef}
              type="button"
              onClick={onClose}
              aria-label={t.lbxCloseAria}
              className="tactile-btn rounded-lg border border-hairline surface-2 p-1.5 ink-primary hover:surface-3"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-12 sm:items-end">
          <div className="min-w-0 sm:col-span-3">
            <label
              htmlFor="lightbox-prompt-select"
              className="mb-1 block text-xs font-semibold ink-secondary"
            >
              {t.lbxSharedPromptLabel}
            </label>
            <select
              id="lightbox-prompt-select"
              value={selectedPromptId}
              onChange={(e) => onSelectPromptId(e.target.value)}
              className="w-full rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-semibold ink-primary"
            >
              {promptIds.map((pid) => (
                <option key={pid} value={pid}>
                  {pid}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0 sm:col-span-3">
            <label
              htmlFor="lightbox-engine-a"
              className="mb-1 block text-xs font-semibold text-[#56B4E9]"
            >
              {t.lbxLeftEngineA}
            </label>
            <select
              id="lightbox-engine-a"
              value={engineA.engine_id}
              onChange={(e) => onSelectEngineA(e.target.value)}
              className="w-full rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-semibold ink-primary"
            >
              {engines.map((eng) => (
                <option key={eng.engine_id} value={eng.engine_id}>
                  {eng.display_name} ({eng.avg_render_s.toFixed(1)}s)
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0 sm:col-span-3">
            <label
              htmlFor="lightbox-engine-b"
              className="mb-1 block text-xs font-semibold text-[#E69F00]"
            >
              {t.lbxRightEngineB}
            </label>
            <select
              id="lightbox-engine-b"
              value={engineB.engine_id}
              onChange={(e) => onSelectEngineB(e.target.value)}
              className="w-full rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-semibold ink-primary"
            >
              {engines.map((eng) => (
                <option key={eng.engine_id} value={eng.engine_id}>
                  {eng.display_name} ({eng.avg_render_s.toFixed(1)}s)
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0 sm:col-span-3">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-1 text-xs">
              <label
                htmlFor="ab-split-slider"
                className="font-semibold ink-secondary"
              >
                {t.lbxSplitCurtainLabel}
              </label>
              <span className="font-mono font-bold ink-primary tabular-nums">
                {splitPct}% / {100 - splitPct}%
              </span>
            </div>
            <input
              id="ab-split-slider"
              type="range"
              min={0}
              max={100}
              step={1}
              value={splitPct}
              onChange={(e) => onChangeSplitPct(Number(e.target.value))}
              aria-label={fmt(t.lbxSplitSliderAria, { pct: splitPct })}
              className="h-2 w-full cursor-pointer accent-[#56B4E9]"
            />
          </div>
        </div>

        <div
          className={`grid grid-cols-1 gap-4 ${
            loupeEnabled ? 'lg:grid-cols-12' : ''
          }`}
        >
          <div className={loupeEnabled ? 'lg:col-span-7' : ''}>
            <div className="overflow-hidden rounded-xl border border-hairline surface-canvas">
              <svg
                ref={svgCanvasRef}
                viewBox="0 0 1024 1024"
                className="h-auto w-full cursor-crosshair select-none touch-none"
                role="img"
                aria-label={fmt(t.lbxSvgAria, {
                  engineA: engineA.display_name,
                  engineB: engineB.display_name,
                })}
                onPointerDown={(e) => {
                  setDraggingSplit(true);
                  updatePointerCoordinates(e.clientX, e.clientY, true);
                }}
                onPointerMove={(e) => {
                  updatePointerCoordinates(
                    e.clientX,
                    e.clientY,
                    draggingSplit
                  );
                }}
                onPointerUp={() => setDraggingSplit(false)}
                onPointerLeave={() => setDraggingSplit(false)}
              >
                <defs>
                  <pattern
                    id="rgba-alpha-checker"
                    width="32"
                    height="32"
                    patternUnits="userSpaceOnUse"
                  >
                    <rect width="32" height="32" fill="#1E1E24" />
                    <rect width="16" height="16" fill="#2E2E38" />
                    <rect x="16" y="16" width="16" height="16" fill="#2E2E38" />
                  </pattern>
                  <clipPath id="left-engine-a-clip">
                    <rect x="0" y="0" width={splitPx} height="1024" />
                  </clipPath>
                </defs>

                <rect
                  width="1024"
                  height="1024"
                  fill={checkerboard ? 'url(#rgba-alpha-checker)' : '#0D0D11'}
                />

                {!brokenB ? (
                  <image
                    href={srcB}
                    x="0"
                    y="0"
                    width="1024"
                    height="1024"
                    preserveAspectRatio="xMidYMid slice"
                  />
                ) : (
                  <g>
                    <circle
                      cx="640"
                      cy="512"
                      r="220"
                      fill="#E69F00"
                      fillOpacity="0.18"
                      stroke="#E69F00"
                      strokeWidth="5"
                    />
                    <text
                      x="680"
                      y="520"
                      textAnchor="middle"
                      fill="#FAFAFA"
                      fontSize="32"
                      fontFamily="ui-monospace, monospace"
                    >
                      {engineB.display_name}
                    </text>
                  </g>
                )}

                <g clipPath="url(#left-engine-a-clip)">
                  <rect
                    width="1024"
                    height="1024"
                    fill={checkerboard ? 'url(#rgba-alpha-checker)' : '#0D0D11'}
                  />
                  {!brokenA ? (
                    <image
                      href={srcA}
                      x="0"
                      y="0"
                      width="1024"
                      height="1024"
                      preserveAspectRatio="xMidYMid slice"
                    />
                  ) : (
                    <g>
                      <circle
                        cx="384"
                        cy="512"
                        r="220"
                        fill="#56B4E9"
                        fillOpacity="0.18"
                        stroke="#56B4E9"
                        strokeWidth="5"
                      />
                      <text
                        x="340"
                        y="520"
                        textAnchor="middle"
                        fill="#FAFAFA"
                        fontSize="32"
                        fontFamily="ui-monospace, monospace"
                      >
                        {engineA.display_name}
                      </text>
                    </g>
                  )}
                </g>

                <line
                  x1={splitPx}
                  y1="0"
                  x2={splitPx}
                  y2="1024"
                  stroke="#FFFFFF"
                  strokeWidth="3"
                />
                <circle
                  cx={splitPx}
                  cy="512"
                  r="22"
                  fill="#09090B"
                  stroke="#FFFFFF"
                  strokeWidth="3"
                />
                <text
                  x={splitPx}
                  y="518"
                  textAnchor="middle"
                  fill="#FFFFFF"
                  fontSize="16"
                  fontWeight="700"
                  fontFamily="ui-monospace, monospace"
                >
                  A|B
                </text>

                {loupeEnabled && (
                  <rect
                    x={cropX}
                    y={cropY}
                    width={loupeWindow}
                    height={loupeWindow}
                    fill="none"
                    stroke="#56B4E9"
                    strokeWidth="3"
                    strokeDasharray="10 6"
                  />
                )}
              </svg>
            </div>
          </div>

          {loupeEnabled && (
            <div className="min-w-0 lg:col-span-5 flex flex-col justify-between space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <div className="min-w-0 space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="truncate font-bold text-[#56B4E9]">
                      A: {engineA.display_name}
                    </span>
                    <span className="font-mono text-[11px] ink-muted tabular-nums">
                      2.5&times;
                    </span>
                  </div>
                  <div className="overflow-hidden rounded-xl border border-[#56B4E9] surface-canvas aspect-square">
                    <svg
                      viewBox={`${cropX.toFixed(1)} ${cropY.toFixed(1)} ${loupeWindow} ${loupeWindow}`}
                      className="h-full w-full"
                      role="img"
                      aria-label={fmt(t.lbxLoupeAria, {
                        engine: engineA.display_name,
                        x: focusCoords.x,
                        y: focusCoords.y,
                      })}
                    >
                      <rect
                        x="0"
                        y="0"
                        width="1024"
                        height="1024"
                        fill={
                          checkerboard ? 'url(#rgba-alpha-checker)' : '#0D0D11'
                        }
                      />
                      {!brokenA ? (
                        <image
                          href={srcA}
                          x="0"
                          y="0"
                          width="1024"
                          height="1024"
                        />
                      ) : (
                        <text
                          x={cropX + loupeHalf}
                          y={cropY + loupeHalf}
                          textAnchor="middle"
                          fill="#56B4E9"
                          fontSize="24"
                          fontFamily="ui-monospace, monospace"
                        >
                          {engineA.display_name} (2.5x)
                        </text>
                      )}
                    </svg>
                  </div>
                  <div className="font-mono text-[11px] ink-secondary tabular-nums">
                    {renderA.elapsed_s.toFixed(1)}s &middot; {renderA.steps}{' '}
                    {t.mmStepsUnit} &middot;{' '}
                    {renderA.transparent_pct.toFixed(1)}
                    {t.lbxAlphaSuffix}
                  </div>
                </div>

                <div className="min-w-0 space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="truncate font-bold text-[#E69F00]">
                      B: {engineB.display_name}
                    </span>
                    <span className="font-mono text-[11px] ink-muted tabular-nums">
                      2.5&times;
                    </span>
                  </div>
                  <div className="overflow-hidden rounded-xl border border-[#E69F00] surface-canvas aspect-square">
                    <svg
                      viewBox={`${cropX.toFixed(1)} ${cropY.toFixed(1)} ${loupeWindow} ${loupeWindow}`}
                      className="h-full w-full"
                      role="img"
                      aria-label={fmt(t.lbxLoupeAria, {
                        engine: engineB.display_name,
                        x: focusCoords.x,
                        y: focusCoords.y,
                      })}
                    >
                      <rect
                        x="0"
                        y="0"
                        width="1024"
                        height="1024"
                        fill={
                          checkerboard ? 'url(#rgba-alpha-checker)' : '#0D0D11'
                        }
                      />
                      {!brokenB ? (
                        <image
                          href={srcB}
                          x="0"
                          y="0"
                          width="1024"
                          height="1024"
                        />
                      ) : (
                        <text
                          x={cropX + loupeHalf}
                          y={cropY + loupeHalf}
                          textAnchor="middle"
                          fill="#E69F00"
                          fontSize="24"
                          fontFamily="ui-monospace, monospace"
                        >
                          {engineB.display_name} (2.5x)
                        </text>
                      )}
                    </svg>
                  </div>
                  <div className="font-mono text-[11px] ink-secondary tabular-nums">
                    {renderB.elapsed_s.toFixed(1)}s &middot; {renderB.steps}{' '}
                    {t.mmStepsUnit} &middot;{' '}
                    {renderB.transparent_pct.toFixed(1)}
                    {t.lbxAlphaSuffix}
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-hairline surface-2 p-3 space-y-2.5 text-xs">
                <div className="font-mono text-[11px] font-semibold ink-primary tabular-nums">
                  {fmt(t.lbxSyncCoordTitle, {
                    x: focusCoords.x,
                    y: focusCoords.y,
                  })}
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label
                      htmlFor="loupe-x-slider"
                      className="block text-[11px] ink-muted"
                    >
                      {fmt(t.lbxLoupeX, { x: focusCoords.x })}
                    </label>
                    <input
                      id="loupe-x-slider"
                      type="range"
                      min={0}
                      max={1024}
                      value={focusCoords.x}
                      onChange={(e) =>
                        onChangeFocusCoords({
                          ...focusCoords,
                          x: Number(e.target.value),
                        })
                      }
                      className="h-1.5 w-full accent-[#56B4E9]"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="loupe-y-slider"
                      className="block text-[11px] ink-muted"
                    >
                      {fmt(t.lbxLoupeY, { y: focusCoords.y })}
                    </label>
                    <input
                      id="loupe-y-slider"
                      type="range"
                      min={0}
                      max={1024}
                      value={focusCoords.y}
                      onChange={(e) =>
                        onChangeFocusCoords({
                          ...focusCoords,
                          y: Number(e.target.value),
                        })
                      }
                      className="h-1.5 w-full accent-[#56B4E9]"
                    />
                  </div>
                </div>

                <div className="border-t border-hairline pt-2 space-y-1">
                  <div className="font-semibold ink-primary">
                    {t.lbxDeterministicPromptTitle}
                  </div>
                  <p
                    lang={englishPartLang}
                    className="text-xs leading-relaxed ink-secondary"
                  >
                    {renderA.prompt}
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
