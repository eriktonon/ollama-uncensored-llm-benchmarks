import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react';
import type {
  CanonicalBundleV2,
  KvQuantMode,
  ObservatoryTab,
} from './types/benchmark';
import { resolveBaseAsset } from './lib/assets';
import { computeUsableVramGb, evaluateCatalogForGpu } from './lib/vram';
import { computeTaskRouterPodium } from './lib/router';
import {
  DEFAULT_OBSERVATORY_STATE,
  parseUrlState,
  resolveInitialUrlState,
  syncStateToBrowserUrl,
  type ObservatoryUrlState,
} from './lib/urlState';
import {
  I18nProvider,
  LOCALE_STORAGE_KEY,
  TRANSLATIONS,
  type Locale,
} from './i18n';
import { formatTemplate } from './i18n/types';
import {
  ErrorBoundary,
  FetchErrorPanel,
  ObservatorySkeleton,
} from './components/ErrorBoundary';
import { HeaderBar } from './components/HeaderBar';
import { GpuCalculatorBar } from './components/GpuCalculatorBar';
import { TaskRouterSection } from './components/TaskRouterSection';
import { ParetoScatterPlot } from './components/ParetoScatterPlot';
import { LeaderboardMatrix } from './components/LeaderboardMatrix';

const LazyComparisonDrawer = lazy(
  () => import('./components/ComparisonDrawer')
);
const LazyConfigCopyModal = lazy(
  () => import('./components/ConfigCopyModal')
);
const LazyMultimodalSuite = lazy(
  () => import('./components/MultimodalSuite')
);

interface AppProps {
  initialBundle?: CanonicalBundleV2;
}

function detectInitialTheme(): 'dark' | 'light' {
  if (typeof window === 'undefined') return 'dark';
  try {
    const stored = window.localStorage?.getItem('observatory-theme');
    if (stored === 'light' || stored === 'dark') return stored;
    if (
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-color-scheme: light)').matches
    ) {
      return 'light';
    }
  } catch {
    // Default to dark mode in restricted environments
  }
  return 'dark';
}

export function App({ initialBundle }: AppProps) {
  const [bundle, setBundle] = useState<CanonicalBundleV2 | null>(
    initialBundle ?? null
  );
  const [loading, setLoading] = useState<boolean>(!initialBundle);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);

  const [theme, setTheme] = useState<'dark' | 'light'>(detectInitialTheme);
  const [urlState, setUrlState] = useState<ObservatoryUrlState>(() =>
    typeof window !== 'undefined'
      ? resolveInitialUrlState(window.location.search)
      : DEFAULT_OBSERVATORY_STATE
  );

  const [accuracyWeight, setAccuracyWeight] = useState<number>(75);
  const [hideIncompatible, setHideIncompatible] = useState<boolean>(false);
  const [includeOffloadRuns, setIncludeOffloadRuns] = useState<boolean>(false);
  const [compareDrawerOpen, setCompareDrawerOpen] = useState<boolean>(() =>
    typeof window !== 'undefined'
      ? resolveInitialUrlState(window.location.search).compare.length >= 2
      : false
  );

  const activeDict = TRANSLATIONS[urlState.lang] ?? TRANSLATIONS.en;
  const dataUrl = resolveBaseAsset('data/benchmarks.canonical.v2.json');

  // Apply Dark / Light OKLCH theme attribute on <html>
  useEffect(() => {
    if (typeof document === 'undefined') return;
    document.documentElement.setAttribute('data-theme', theme);
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute(
        'content',
        theme === 'dark' ? '#09090B' : '#F7F8FA'
      );
    }
    try {
      window.localStorage?.setItem('observatory-theme', theme);
    } catch {
      // Ignore storage restrictions
    }
  }, [theme]);

  // WCAG 3.1.1 Language of Page: synchronize <html lang>, document.title, and localStorage
  useEffect(() => {
    if (typeof document !== 'undefined') {
      document.documentElement.lang = urlState.lang;
      document.title = activeDict.documentTitle;
    }
    if (typeof window !== 'undefined') {
      try {
        window.localStorage?.setItem(LOCALE_STORAGE_KEY, urlState.lang);
      } catch {
        // Ignore storage restrictions
      }
    }
  }, [urlState.lang, activeDict.documentTitle]);

  // Fetch ./data/benchmarks.canonical.v2.json at runtime when initialBundle is not injected
  useEffect(() => {
    if (initialBundle) {
      setBundle(initialBundle);
      setLoading(false);
      setFetchError(null);
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    setFetchError(null);

    fetch(dataUrl, { signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} ${res.statusText}`);
        }
        const json = (await res.json()) as CanonicalBundleV2;
        if (
          !json ||
          !Array.isArray(json.models) ||
          !Array.isArray(json.gpu_presets)
        ) {
          throw new Error('Malformed CanonicalBundleV2 JSON payload.');
        }
        setBundle(json);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        const msg =
          err instanceof Error ? err.message : 'Network error fetching bundle.';
        setFetchError(msg);
        setLoading(false);
      });

    return () => controller.abort();
  }, [initialBundle, dataUrl, reloadNonce]);

  // Two-way URL state sync: push state changes to window.location.search
  useEffect(() => {
    syncStateToBrowserUrl(urlState);
  }, [urlState]);

  // Listen to browser Back / Forward popstate navigation
  useEffect(() => {
    const handlePopState = () => {
      setUrlState((prev) =>
        parseUrlState(window.location.search, {
          ...DEFAULT_OBSERVATORY_STATE,
          lang: prev.lang,
        })
      );
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  const selectedGpu = useMemo(() => {
    if (!bundle || bundle.gpu_presets.length === 0) return null;
    return (
      bundle.gpu_presets.find((g) => g.id === urlState.gpu) ??
      bundle.gpu_presets.find((g) => g.id === 'rtx5080-16g') ??
      bundle.gpu_presets[0]!
    );
  }, [bundle, urlState.gpu]);

  const evaluatedModels = useMemo(() => {
    if (!bundle || !selectedGpu) return [];
    return evaluateCatalogForGpu(bundle.models, bundle.runs, selectedGpu, {
      selectedCtx: urlState.ctx,
      kvQuant: urlState.kv,
      appleWiredBoost88: urlState.metal88,
      customVramOverrideGb: urlState.customVramGb,
      includeOffloadRuns,
    });
  }, [
    bundle,
    selectedGpu,
    urlState.ctx,
    urlState.kv,
    urlState.metal88,
    urlState.customVramGb,
    includeOffloadRuns,
  ]);

  const usableVramGb = useMemo(() => {
    if (!selectedGpu) return 16;
    return computeUsableVramGb(
      selectedGpu,
      urlState.metal88,
      urlState.customVramGb
    );
  }, [selectedGpu, urlState.metal88, urlState.customVramGb]);

  const updateUrlField = useCallback(
    <K extends keyof ObservatoryUrlState>(
      key: K,
      value: ObservatoryUrlState[K]
    ) => {
      setUrlState((prev) => ({ ...prev, [key]: value }));
    },
    []
  );

  const handleChangeLocale = useCallback((nextLang: Locale) => {
    setUrlState((prev) => ({ ...prev, lang: nextLang }));
  }, []);

  const handleToggleCompare = useCallback((modelId: string) => {
    setUrlState((prev) => {
      if (prev.compare.includes(modelId)) {
        return {
          ...prev,
          compare: prev.compare.filter((id) => id !== modelId),
        };
      }
      if (prev.compare.length >= 4) {
        return {
          ...prev,
          compare: [...prev.compare.slice(1), modelId],
        };
      }
      return {
        ...prev,
        compare: [...prev.compare, modelId],
      };
    });
  }, []);

  const handleOpenOrSeedCompare = useCallback(() => {
    if (!bundle) return;
    if (urlState.compare.length >= 2) {
      setCompareDrawerOpen(true);
      return;
    }
    const podium = computeTaskRouterPodium(
      evaluatedModels,
      urlState.domains,
      bundle.scenarios,
      accuracyWeight
    );
    const seeded = [...urlState.compare];
    for (const candidate of [
      podium.bestOverall,
      podium.speedLeader,
      podium.compactEfficiency,
    ]) {
      if (candidate && seeded.length < 2) {
        const id = candidate.evaluated.model.model_id;
        if (!seeded.includes(id)) {
          seeded.push(id);
        }
      }
    }
    if (seeded.length >= 2) {
      setUrlState((prev) => ({ ...prev, compare: seeded }));
    }
    setCompareDrawerOpen(true);
  }, [
    bundle,
    urlState.compare,
    urlState.domains,
    evaluatedModels,
    accuracyWeight,
  ]);

  // Global "C" shortcut to toggle Comparison Drawer
  useEffect(() => {
    const handleKey = (e: KeyboardEvent) => {
      if (
        (e.key !== 'c' && e.key !== 'C') ||
        e.metaKey ||
        e.ctrlKey ||
        e.altKey
      ) {
        return;
      }
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (
        tag === 'input' ||
        tag === 'textarea' ||
        tag === 'select' ||
        target?.isContentEditable
      ) {
        return;
      }
      e.preventDefault();
      if (compareDrawerOpen) {
        setCompareDrawerOpen(false);
      } else {
        handleOpenOrSeedCompare();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [compareDrawerOpen, handleOpenOrSeedCompare]);

  const selectedCompareEvaluated = useMemo(() => {
    const byId = new Map(evaluatedModels.map((e) => [e.model.model_id, e]));
    return urlState.compare
      .map((id) => byId.get(id))
      .filter((x): x is NonNullable<typeof x> => Boolean(x));
  }, [evaluatedModels, urlState.compare]);

  const activeConfigModel = useMemo(() => {
    if (!urlState.model) return null;
    return (
      evaluatedModels.find((e) => e.model.model_id === urlState.model) ?? null
    );
  }, [evaluatedModels, urlState.model]);

  return (
    <I18nProvider
      locale={urlState.lang}
      onChangeLocale={handleChangeLocale}
    >
      <ErrorBoundary
        title={activeDict.errorBoundaryTitle}
        fallbackMessage={activeDict.errorBoundaryFallback}
        reloadLabel={activeDict.errorBoundaryReload}
      >
        <div className="min-h-screen surface-canvas ink-primary flex flex-col">
          <a href="#main-content" className="skip-link">
            {activeDict.skipToMain}
          </a>

          {loading && <ObservatorySkeleton />}

          {!loading && fetchError && (
            <FetchErrorPanel
              errorMessage={fetchError}
              dataUrl={dataUrl}
              onRetry={() => setReloadNonce((n) => n + 1)}
            />
          )}

          {!loading && !fetchError && bundle && selectedGpu && (
            <>
              <HeaderBar
                bundle={bundle}
                theme={theme}
                onToggleTheme={() =>
                  setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))
                }
                compareCount={selectedCompareEvaluated.length}
                onOpenCompare={handleOpenOrSeedCompare}
              />

              {/* Module 1: Sticky "Fits My GPU" Hardware & KV-Cache Calculator */}
              <GpuCalculatorBar
                gpuPresets={bundle.gpu_presets}
                selectedGpu={selectedGpu}
                onSelectGpuId={(gpuId) => updateUrlField('gpu', gpuId)}
                customVramGb={urlState.customVramGb}
                onChangeCustomVramGb={(vram) =>
                  updateUrlField('customVramGb', vram)
                }
                selectedCtx={urlState.ctx}
                onChangeCtx={(ctx) => updateUrlField('ctx', ctx)}
                kvQuant={urlState.kv}
                onChangeKvQuant={(kv: KvQuantMode) => updateUrlField('kv', kv)}
                appleWiredBoost88={urlState.metal88}
                onToggleAppleWiredBoost88={(enabled) =>
                  updateUrlField('metal88', enabled)
                }
                hideIncompatible={hideIncompatible}
                onToggleHideIncompatible={setHideIncompatible}
                evaluatedModels={evaluatedModels}
              />

              <main
                id="main-content"
                tabIndex={-1}
                className="mx-auto w-full max-w-[1440px] flex-1 space-y-6 px-4 py-6 pb-24 sm:px-6"
              >
                {/* Module 2: Multi-Domain Task Router & Top-3 Bento Podium */}
                <TaskRouterSection
                  scenarios={bundle.scenarios}
                  routingPresets={bundle.routing_presets}
                  selectedDomains={urlState.domains}
                  onChangeDomains={(domains) =>
                    updateUrlField('domains', domains)
                  }
                  accuracyWeight={accuracyWeight}
                  onChangeAccuracyWeight={setAccuracyWeight}
                  evaluatedModels={evaluatedModels}
                  selectedGpu={selectedGpu}
                  compareList={urlState.compare}
                  onToggleCompare={handleToggleCompare}
                  onOpenConfig={(modelId) => updateUrlField('model', modelId)}
                />

                {/* Module 3: Keyboard-Accessible SVG Pareto Frontier Scatter Plot */}
                <ParetoScatterPlot
                  evaluatedModels={evaluatedModels}
                  usableVramGb={usableVramGb}
                  includeOffloadRuns={includeOffloadRuns}
                  onToggleIncludeOffloadRuns={setIncludeOffloadRuns}
                  compareList={urlState.compare}
                  onToggleCompare={handleToggleCompare}
                  onOpenConfig={(modelId) => updateUrlField('model', modelId)}
                />

                {/* Module 4: Master Leaderboard & 39x10 OKLCH Cividis Matrix Tabs */}
                <LeaderboardMatrix
                  evaluatedModels={evaluatedModels}
                  scenarios={bundle.scenarios}
                  activeTab={urlState.tab}
                  onChangeTab={(tab: ObservatoryTab) =>
                    updateUrlField('tab', tab)
                  }
                  hideIncompatible={hideIncompatible}
                  compareList={urlState.compare}
                  onToggleCompare={handleToggleCompare}
                  onOpenConfig={(modelId) => updateUrlField('model', modelId)}
                />

                {/* Module 6: Multimodal Suite 11 (1024x1024) A/B Lightbox & 2.5x Loupe */}
                <Suspense
                  fallback={
                    <div className="h-48 animate-pulse rounded-xl border border-hairline surface-1" />
                  }
                >
                  <LazyMultimodalSuite
                    engines={bundle.multimodal_suite.engines}
                    repoUrl={bundle.repo_url}
                  />
                </Suspense>
              </main>

              <footer className="border-t border-hairline surface-1 py-5 text-xs ink-secondary">
                <div className="mx-auto flex max-w-[1440px] flex-col gap-2 px-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
                  <div className="font-mono tabular-nums">
                    {formatTemplate(activeDict.footerMeta, {
                      version: bundle.schema_version,
                      timestamp: bundle.generated_at_utc,
                    })}
                  </div>
                  <div className="flex flex-wrap items-center gap-3">
                    <span>
                      {activeDict.footerShortcutsLabel}{' '}
                      <kbd className="rounded border border-hairline surface-2 px-1 font-mono text-[11px]">
                        /
                      </kbd>{' '}
                      {activeDict.footerShortcutSearch} &middot;{' '}
                      <kbd className="rounded border border-hairline surface-2 px-1 font-mono text-[11px]">
                        C
                      </kbd>{' '}
                      {activeDict.footerShortcutCompare} &middot;{' '}
                      <kbd className="rounded border border-hairline surface-2 px-1 font-mono text-[11px]">
                        Esc
                      </kbd>{' '}
                      {activeDict.footerShortcutDismiss}
                    </span>
                    <a
                      href={bundle.repo_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="font-semibold text-[#56B4E9] hover:underline"
                    >
                      {activeDict.footerGithubRepo}
                    </a>
                  </div>
                </div>
              </footer>

              {/* Module 5a: 2-to-4 Model Comparison Drawer */}
              {(selectedCompareEvaluated.length > 0 || compareDrawerOpen) && (
                <Suspense fallback={null}>
                  <LazyComparisonDrawer
                    selectedEvaluated={selectedCompareEvaluated}
                    scenarios={bundle.scenarios}
                    isOpen={compareDrawerOpen}
                    onOpen={() => setCompareDrawerOpen(true)}
                    onClose={() => setCompareDrawerOpen(false)}
                    onRemoveModel={handleToggleCompare}
                    onClearAll={() => {
                      updateUrlField('compare', []);
                      setCompareDrawerOpen(false);
                    }}
                    onOpenConfig={(modelId) => updateUrlField('model', modelId)}
                  />
                </Suspense>
              )}

              {/* Module 5b: 1-Click 5-Format Config Copy Popover/Modal */}
              {activeConfigModel && (
                <Suspense fallback={null}>
                  <LazyConfigCopyModal
                    evaluatedModel={activeConfigModel}
                    selectedCtx={urlState.ctx}
                    kvQuant={urlState.kv}
                    onClose={() => updateUrlField('model', null)}
                  />
                </Suspense>
              )}
            </>
          )}
        </div>
      </ErrorBoundary>
    </I18nProvider>
  );
}

export default App;
