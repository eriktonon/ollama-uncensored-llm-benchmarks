import { lazy, Suspense, useEffect, useMemo, useState } from 'react';
import {
  Check,
  Columns,
  Copy,
  ExternalLink,
  Layers,
  Maximize2,
  ShieldCheck,
  Terminal,
  UploadCloud,
} from 'lucide-react';
import type {
  MultimodalEngineV2,
  MultimodalRenderV2,
} from '../types/benchmark';
import { resolveBaseAsset } from '../lib/assets';
import { useI18n } from '../i18n';

const LazyMultimodalAbLightbox = lazy(
  () => import('./MultimodalAbLightbox')
);

interface MultimodalSuiteProps {
  engines: MultimodalEngineV2[];
  repoUrl: string;
}

export function MultimodalSuite({ engines, repoUrl }: MultimodalSuiteProps) {
  const { locale, t, fmt } = useI18n();
  const englishPartLang = locale !== 'en' ? 'en' : undefined;

  const promptIds = useMemo(() => {
    const ids: string[] = [];
    const seen = new Set<string>();
    for (const eng of engines) {
      for (const r of eng.renders) {
        if (!seen.has(r.id)) {
          seen.add(r.id);
          ids.push(r.id);
        }
      }
    }
    return ids;
  }, [engines]);

  const [selectedPromptId, setSelectedPromptId] = useState<string>(
    () => promptIds[0] ?? 'IMG-01'
  );
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [engineAId, setEngineAId] = useState<string>(
    () => engines[0]?.engine_id ?? ''
  );
  const [engineBId, setEngineBId] = useState<string>(
    () => engines[1]?.engine_id ?? engines[0]?.engine_id ?? ''
  );
  const [splitPct, setSplitPct] = useState(50);
  const [loupeEnabled, setLoupeEnabled] = useState(true);
  const [checkerboard, setCheckerboard] = useState(false);
  const [focusCoords, setFocusCoords] = useState<{ x: number; y: number }>({
    x: 512,
    y: 512,
  });
  const [brokenAssets, setBrokenAssets] = useState<Record<string, boolean>>({});
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [copiedCli, setCopiedCli] = useState(false);
  const [copiedEngineId, setCopiedEngineId] = useState<string | null>(null);

  useEffect(() => {
    if (promptIds.length > 0 && !promptIds.includes(selectedPromptId)) {
      setSelectedPromptId(promptIds[0]!);
    }
  }, [promptIds, selectedPromptId]);

  useEffect(() => {
    if (engines.length > 0 && !engines.some((e) => e.engine_id === engineAId)) {
      setEngineAId(engines[0]!.engine_id);
    }
    if (engines.length > 0 && !engines.some((e) => e.engine_id === engineBId)) {
      setEngineBId((engines[1] ?? engines[0])!.engine_id);
    }
  }, [engines, engineAId, engineBId]);

  const activePromptRenders = useMemo(() => {
    return engines
      .map((engine) => {
        const render =
          engine.renders.find((r) => r.id === selectedPromptId) ??
          engine.renders[0] ??
          null;
        return render ? { engine, render } : null;
      })
      .filter(
        (x): x is { engine: MultimodalEngineV2; render: MultimodalRenderV2 } =>
          x !== null
      );
  }, [engines, selectedPromptId]);

  const engineA =
    engines.find((e) => e.engine_id === engineAId) ?? engines[0] ?? null;
  const engineB =
    engines.find((e) => e.engine_id === engineBId) ??
    engines[1] ??
    engines[0] ??
    null;

  const renderA =
    engineA?.renders.find((r) => r.id === selectedPromptId) ??
    engineA?.renders[0] ??
    null;
  const renderB =
    engineB?.renders.find((r) => r.id === selectedPromptId) ??
    engineB?.renders[0] ??
    null;

  const markBroken = (assetPath: string) => {
    setBrokenAssets((prev) =>
      prev[assetPath] ? prev : { ...prev, [assetPath]: true }
    );
  };

  const openLightboxForEngine = (clickedEngineId: string, promptId: string) => {
    setSelectedPromptId(promptId);
    setEngineAId(clickedEngineId);
    const partner =
      engines.find((e) => e.engine_id !== clickedEngineId) ?? engines[0];
    if (partner) {
      setEngineBId(partner.engine_id);
    }
    setLightboxOpen(true);
  };

  const handleCopyEngineRun = async (eng: MultimodalEngineV2) => {
    const cmd = `ollama run ${eng.ollama_repo}:${eng.ollama_tag}`;
    try {
      await navigator.clipboard.writeText(cmd);
      setCopiedEngineId(eng.engine_id);
      window.setTimeout(() => setCopiedEngineId(null), 2000);
    } catch {
      // Ignore in test runner
    }
  };

  const handleCopyPromptSeed = async () => {
    const ref = renderA ?? renderB;
    if (!ref) return;
    const payload = JSON.stringify(
      {
        id: ref.id,
        domain: ref.domain,
        resolution: ref.resolution,
        steps: ref.steps,
        seed: ref.seed,
        prompt: ref.prompt,
      },
      null,
      2
    );
    try {
      await navigator.clipboard.writeText(payload);
      setCopiedPrompt(true);
      window.setTimeout(() => setCopiedPrompt(false), 2000);
    } catch {
      // Ignore in test runner
    }
  };

  const benchCliCommand =
    'cargo run --release -p ollama-bench -- run eriktonon/qwen3-coder-uncensored:30b-a3b';

  const handleCopyBenchCli = async () => {
    try {
      await navigator.clipboard.writeText(benchCliCommand);
      setCopiedCli(true);
      window.setTimeout(() => setCopiedCli(false), 2000);
    } catch {
      // Ignore in test runner
    }
  };

  return (
    <section
      id="multimodal-suite"
      aria-labelledby="multimodal-heading"
      className="space-y-4"
    >
      <div className="rounded-xl border border-hairline surface-1 p-4 sm:p-5 space-y-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Layers
                className="h-4 w-4 shrink-0 text-[#CC79A7]"
                aria-hidden="true"
              />
              <h2
                id="multimodal-heading"
                className="text-base font-bold tracking-tight ink-primary sm:text-lg"
              >
                {t.mmTitle}
              </h2>
            </div>
            <p className="mt-0.5 text-xs ink-secondary">
              {t.mmSubtitlePre} <code className="font-mono">tok/s</code> (
              <code className="font-mono">AD-5</code>). {t.mmSubtitlePost}
            </p>
          </div>

          {engines.length >= 1 && (
            <button
              type="button"
              onClick={() => setLightboxOpen(true)}
              className="tactile-btn inline-flex items-center gap-1.5 rounded-lg bg-[#0072B2] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#005f94]"
            >
              <Columns className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>{t.mmLaunchLightbox}</span>
            </button>
          )}
        </div>

        {engines.length > 0 && (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {engines.map((eng) => (
              <article
                key={eng.engine_id}
                className="min-w-0 flex flex-col justify-between rounded-xl border border-hairline surface-2 p-3.5 space-y-3"
              >
                <div className="space-y-1.5">
                  <div className="flex items-start justify-between gap-2">
                    <h3 className="text-sm font-bold ink-primary">
                      {eng.display_name}
                    </h3>
                    <span className="shrink-0 rounded border border-[#009E73] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[#009E73]">
                      {t.mmGatePrefix} {eng.gate_score}
                    </span>
                  </div>
                  <div className="font-mono text-[11px] ink-muted">
                    {eng.precision} &middot; {eng.steps} {t.mmStepsUnit} &middot;{' '}
                    {eng.license_spdx}
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
                  <div className="rounded border border-hairline surface-1 p-1.5">
                    <div className="truncate text-[10px] ink-muted">
                      {t.mmAvgRender}
                    </div>
                    <div className="font-bold ink-primary">
                      {eng.avg_render_s.toFixed(1)}s
                    </div>
                  </div>
                  <div className="rounded border border-hairline surface-1 p-1.5">
                    <div className="truncate text-[10px] ink-muted">
                      {t.mmPeakVram}
                    </div>
                    <div className="font-bold ink-primary">
                      {eng.peak_vram_gb.toFixed(1)}G
                    </div>
                  </div>
                  <div className="rounded border border-hairline surface-1 p-1.5">
                    <div className="truncate text-[10px] ink-muted">
                      {t.mmVlmCtrl}
                    </div>
                    <div className="font-bold ink-primary">
                      {eng.controller_decode_tok_s.toFixed(0)} t/s
                    </div>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2 pt-1">
                  <code className="truncate font-mono text-[11px] ink-secondary">
                    {eng.ollama_repo}:{eng.ollama_tag}
                  </code>
                  <button
                    type="button"
                    onClick={() => handleCopyEngineRun(eng)}
                    className="tactile-btn inline-flex shrink-0 items-center gap-1 rounded border border-hairline surface-1 px-2 py-1 text-[11px] font-semibold ink-primary hover:surface-3"
                    aria-label={fmt(t.mmCopyRunAria, {
                      name: eng.display_name,
                    })}
                  >
                    {copiedEngineId === eng.engine_id ? (
                      <>
                        <Check
                          className="h-3 w-3 text-[#009E73]"
                          aria-hidden="true"
                        />
                        <span>{t.commonCopied}</span>
                      </>
                    ) : (
                      <>
                        <Terminal className="h-3 w-3" aria-hidden="true" />
                        <span>{t.mmCopyRun}</span>
                      </>
                    )}
                  </button>
                </div>
              </article>
            ))}
          </div>
        )}

        {promptIds.length > 0 && (
          <div className="space-y-3 pt-1">
            <div
              role="group"
              aria-label={t.mmPromptGroupAria}
              className="flex flex-wrap items-center gap-1.5"
            >
              {promptIds.map((pid) => {
                const sample =
                  activePromptRenders.find((x) => x.render.id === pid)?.render ??
                  engines.flatMap((e) => e.renders).find((r) => r.id === pid);
                const active = selectedPromptId === pid;
                return (
                  <button
                    key={pid}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setSelectedPromptId(pid)}
                    className={`tactile-btn inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                      active
                        ? 'border-[#56B4E9] bg-[#0072B2] text-white'
                        : 'border-hairline surface-2 ink-secondary hover:ink-primary'
                    }`}
                  >
                    <span className="font-mono">{pid}</span>
                    {sample && (
                      <span lang={englishPartLang} className="opacity-85">
                        &middot; {sample.domain}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {activePromptRenders.map(({ engine, render }) => {
                const resolvedSrc = resolveBaseAsset(render.asset_path);
                const isBroken = Boolean(brokenAssets[render.asset_path]);

                return (
                  <article
                    key={`${engine.engine_id}-${render.id}`}
                    className="group min-w-0 overflow-hidden rounded-xl border border-hairline surface-2 flex flex-col justify-between"
                  >
                    <div className="relative aspect-square w-full overflow-hidden surface-canvas">
                      {!isBroken ? (
                        <img
                          src={resolvedSrc}
                          alt={fmt(t.mmImgAlt, {
                            engine: engine.display_name,
                            id: render.id,
                            domain: render.domain,
                            res: render.resolution,
                          })}
                          loading="lazy"
                          onError={() => markBroken(render.asset_path)}
                          className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                        />
                      ) : (
                        <FallbackRenderSvg
                          engineName={engine.display_name}
                          render={render}
                          ariaLabel={fmt(t.mmFallbackFrameAria, {
                            engine: engine.display_name,
                            id: render.id,
                          })}
                          stepsUnit={t.mmStepsUnit}
                        />
                      )}

                      <button
                        type="button"
                        onClick={() =>
                          openLightboxForEngine(engine.engine_id, render.id)
                        }
                        className="tactile-btn absolute right-2.5 bottom-2.5 inline-flex items-center gap-1.5 rounded-lg border border-strong surface-1/90 px-2.5 py-1.5 text-xs font-semibold ink-primary backdrop-blur-sm hover:surface-3"
                        aria-label={fmt(t.mmInspectCardAria, {
                          engine: engine.display_name,
                          id: render.id,
                        })}
                      >
                        <Maximize2
                          className="h-3.5 w-3.5 shrink-0"
                          aria-hidden="true"
                        />
                        <span>{t.mmAbLoupeBtn}</span>
                      </button>
                    </div>

                    <div className="p-3 space-y-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold ink-primary">
                          {engine.display_name}
                        </span>
                        <span className="font-mono text-[11px] ink-secondary tabular-nums">
                          {render.elapsed_s.toFixed(1)}s &middot;{' '}
                          {render.resolution}
                        </span>
                      </div>
                      <p
                        lang={englishPartLang}
                        className="line-clamp-2 text-xs ink-muted"
                      >
                        {render.prompt}
                      </p>
                      <div className="flex flex-wrap items-center justify-between gap-2 pt-1 font-mono text-[11px] ink-secondary tabular-nums">
                        <span>
                          {t.mmSeedLabel} {render.seed}
                        </span>
                        <span>{render.size_kb.toFixed(0)} KB</span>
                        {render.transparent_pct > 0 && (
                          <span className="text-[#56B4E9]">
                            {fmt(t.mmRgbaAlpha, {
                              pct: render.transparent_pct.toFixed(1),
                            })}
                          </span>
                        )}
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Crowd-Sourced Community GPU Benchmark Submission CTA */}
      <div className="rounded-xl border border-strong surface-1 p-4 sm:p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="min-w-0 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <UploadCloud
                className="h-4 w-4 shrink-0 text-[#009E73]"
                aria-hidden="true"
              />
              <h3 className="text-sm font-bold tracking-tight ink-primary sm:text-base">
                {t.mmCtaTitlePre} <code className="font-mono">ollama-bench</code>
              </h3>
            </div>
            <p className="max-w-[75ch] text-xs ink-secondary">
              {t.mmCtaBodyPre}
              <code className="font-mono">
                data/runs/community/&lt;sha256_12&gt;.json
              </code>
              {t.mmCtaBodyMid1}{' '}
              <code className="font-mono">registry.ollama.ai</code>{' '}
              {t.mmCtaBodyMid2} <code className="font-mono">/api/ps</code>{' '}
              {t.mmCtaBodyMid3} <code className="font-mono">1.15&times;</code>{' '}
              {t.mmCtaBodyPost}
            </p>
            <div className="flex flex-wrap items-center gap-2 pt-1 font-mono text-[11px] ink-muted">
              <span className="inline-flex items-center gap-1 text-[#009E73]">
                <ShieldCheck
                  className="h-3.5 w-3.5 shrink-0"
                  aria-hidden="true"
                />
                <span>{t.mmCtaFiveGate}</span>
              </span>
              <span>&middot;</span>
              <span>{t.mmCtaZeroSsl}</span>
              <span>&middot;</span>
              <span>Apache-2.0</span>
            </div>
          </div>

          <div className="min-w-0 w-full flex flex-col gap-2 sm:w-auto sm:min-w-[360px]">
            <div className="flex items-center justify-between gap-2 rounded-lg border border-hairline surface-canvas px-3 py-2">
              <code className="overflow-x-auto font-mono text-[11px] ink-primary whitespace-nowrap">
                {benchCliCommand}
              </code>
              <button
                type="button"
                onClick={handleCopyBenchCli}
                className="tactile-btn inline-flex shrink-0 items-center gap-1 rounded bg-[#009E73] px-2.5 py-1 text-xs font-semibold text-white hover:bg-[#008561]"
                aria-label={t.mmCtaCopyCliAria}
              >
                {copiedCli ? (
                  <>
                    <Check
                      className="h-3.5 w-3.5 shrink-0"
                      aria-hidden="true"
                    />
                    <span>{t.commonCopied}</span>
                  </>
                ) : (
                  <>
                    <Copy
                      className="h-3.5 w-3.5 shrink-0"
                      aria-hidden="true"
                    />
                    <span>{t.mmCtaCopyCli}</span>
                  </>
                )}
              </button>
            </div>

            <a
              href={repoUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="tactile-btn inline-flex items-center justify-center gap-1.5 rounded-lg border border-hairline surface-2 px-3 py-1.5 text-xs font-semibold ink-primary hover:surface-3"
            >
              <span>{t.mmCtaPrGuide}</span>
              <ExternalLink
                className="h-3.5 w-3.5 shrink-0"
                aria-hidden="true"
              />
            </a>
          </div>
        </div>
      </div>

      {lightboxOpen && engineA && engineB && renderA && renderB && (
        <Suspense fallback={null}>
          <LazyMultimodalAbLightbox
            engines={engines}
            promptIds={promptIds}
            selectedPromptId={selectedPromptId}
            onSelectPromptId={setSelectedPromptId}
            engineA={engineA}
            engineB={engineB}
            onSelectEngineA={setEngineAId}
            onSelectEngineB={setEngineBId}
            renderA={renderA}
            renderB={renderB}
            splitPct={splitPct}
            onChangeSplitPct={setSplitPct}
            loupeEnabled={loupeEnabled}
            onToggleLoupe={() => setLoupeEnabled((v) => !v)}
            checkerboard={checkerboard}
            onToggleCheckerboard={() => setCheckerboard((v) => !v)}
            focusCoords={focusCoords}
            onChangeFocusCoords={setFocusCoords}
            brokenAssets={brokenAssets}
            onMarkBroken={markBroken}
            copiedPrompt={copiedPrompt}
            onCopyPromptSeed={handleCopyPromptSeed}
            onClose={() => setLightboxOpen(false)}
          />
        </Suspense>
      )}
    </section>
  );
}

function FallbackRenderSvg({
  engineName,
  render,
  ariaLabel,
  stepsUnit,
}: {
  engineName: string;
  render: MultimodalRenderV2;
  ariaLabel: string;
  stepsUnit: string;
}) {
  return (
    <svg
      viewBox="0 0 1024 1024"
      className="h-full w-full"
      role="img"
      aria-label={ariaLabel}
    >
      <rect width="1024" height="1024" fill="#121216" />
      <circle
        cx="512"
        cy="470"
        r="240"
        fill="none"
        stroke="#0072B2"
        strokeWidth="6"
        strokeDasharray="18 10"
      />
      <circle
        cx="512"
        cy="470"
        r="140"
        fill="#009E73"
        fillOpacity="0.16"
        stroke="#009E73"
        strokeWidth="4"
      />
      <text
        x="512"
        y="460"
        textAnchor="middle"
        fill="#FAFAFA"
        fontSize="36"
        fontWeight="700"
        fontFamily="ui-monospace, monospace"
      >
        {engineName}
      </text>
      <text
        x="512"
        y="510"
        textAnchor="middle"
        fill="#56B4E9"
        fontSize="26"
        fontFamily="ui-monospace, monospace"
      >
        {render.id} &middot; {render.resolution} &middot; Seed {render.seed}
      </text>
      <text
        x="512"
        y="820"
        textAnchor="middle"
        fill="#9D9DAA"
        fontSize="22"
        fontFamily="ui-sans-serif, system-ui, sans-serif"
      >
        {render.domain} ({render.elapsed_s.toFixed(1)}s, {render.steps}{' '}
        {stepsUnit})
      </text>
    </svg>
  );
}

export default MultimodalSuite;
