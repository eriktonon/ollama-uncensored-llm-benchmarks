export const SUPPORTED_LOCALES = ['en', 'es', 'pt', 'ru'] as const;

export type Locale = (typeof SUPPORTED_LOCALES)[number];

export const LOCALE_STORAGE_KEY = 'observatory-lang';

export interface LocaleOptionMeta {
  code: Locale;
  upper: 'EN' | 'ES' | 'PT' | 'RU';
  nativeName: string;
}

export const LOCALE_OPTIONS: readonly LocaleOptionMeta[] = [
  { code: 'en', upper: 'EN', nativeName: 'English' },
  { code: 'es', upper: 'ES', nativeName: 'Español' },
  { code: 'pt', upper: 'PT', nativeName: 'Português' },
  { code: 'ru', upper: 'RU', nativeName: 'Русский' },
] as const;

const LOCALE_SET: ReadonlySet<string> = new Set<string>(SUPPORTED_LOCALES);

export function isSupportedLocale(
  value: string | null | undefined
): value is Locale {
  if (!value) return false;
  return LOCALE_SET.has(value);
}

export function normalizeLocaleTag(
  rawTag: string | null | undefined
): Locale | null {
  if (!rawTag) return null;
  const cleaned = rawTag.trim().toLowerCase();
  if (cleaned.length === 0) return null;
  const primary = cleaned.split(/[-_]/)[0] ?? '';
  return isSupportedLocale(primary) ? primary : null;
}

export function matchNavigatorLocale(
  languages?: readonly string[],
  primaryLanguage?: string
): Locale {
  const candidates: string[] = [];
  if (Array.isArray(languages)) {
    candidates.push(...languages);
  }
  if (typeof primaryLanguage === 'string' && primaryLanguage.length > 0) {
    candidates.push(primaryLanguage);
  }
  for (const tag of candidates) {
    const matched = normalizeLocaleTag(tag);
    if (matched) return matched;
  }
  return 'en';
}

/**
 * Precedence:
 * 1. Explicit ?lang= in URL query (if valid en|es|pt|ru)
 * 2. localStorage.getItem('observatory-lang') (if valid)
 * 3. navigator.languages / navigator.language prefix match
 * 4. Fallback 'en'
 */
export function detectInitialLocale(search?: string): Locale {
  const queryStr =
    typeof search === 'string'
      ? search
      : typeof window !== 'undefined'
        ? window.location.search
        : '';

  if (queryStr.length > 0) {
    const params = new URLSearchParams(
      queryStr.startsWith('?') ? queryStr.slice(1) : queryStr
    );
    const rawUrlLang = params.get('lang')?.trim().toLowerCase().slice(0, 8);
    if (isSupportedLocale(rawUrlLang)) {
      return rawUrlLang;
    }
  }

  if (typeof window !== 'undefined') {
    try {
      const stored = window.localStorage
        ?.getItem(LOCALE_STORAGE_KEY)
        ?.trim()
        .toLowerCase();
      if (isSupportedLocale(stored)) {
        return stored;
      }
    } catch {
      // Restricted sandbox — ignore storage errors
    }

    if (typeof navigator !== 'undefined') {
      return matchNavigatorLocale(navigator.languages, navigator.language);
    }
  }

  return 'en';
}

export function formatTemplate(
  template: string,
  vars: Record<string, string | number>
): string {
  return template.replace(/\{([a-zA-Z0-9_]+)\}/g, (full, key: string) => {
    const val = vars[key];
    return val !== undefined ? String(val) : full;
  });
}

export interface TranslationDictionary {
  // Document & Global Landmarks
  documentTitle: string;
  skipToMain: string;

  // ErrorBoundary, Skeleton & Fetch Error
  skeletonAriaLabel: string;
  skeletonSrText: string;
  errorBoundaryTitle: string;
  errorBoundaryFallback: string;
  errorBoundaryReload: string;
  fetchErrorTitle: string;
  fetchErrorAttempted: string;
  fetchErrorBuildHintTitle: string;
  fetchErrorBuildHintBody: string;
  fetchErrorRetry: string;

  // HeaderBar & Language Selector
  headerSchemaBadge: string;
  headerSummaryStats: string;
  headerTitle: string;
  headerSubtitle: string;
  headerNavAria: string;
  navTaskRouter: string;
  navParetoPlot: string;
  navLeaderboardMatrix: string;
  navMultimodalSuite: string;
  headerCompareBtn: string;
  headerCompareAria: string;
  headerShareState: string;
  headerUrlCopied: string;
  headerShareAria: string;
  headerShareLiveAnnouncement: string;
  headerOllamaHub: string;
  langSelectorAria: string;
  themeSwitchToLight: string;
  themeSwitchToDark: string;

  // FitBadge (4 Okabe-Ito tiers)
  fitNativeFull: string;
  fitNativeShort: string;
  fitQ8Full: string;
  fitQ8Short: string;
  fitMoeFull: string;
  fitMoeShort: string;
  fitExceedsFull: string;
  fitExceedsShort: string;

  // Module 1: GpuCalculatorBar
  gpuSectionAria: string;
  gpuPresetLabel: string;
  gpuOptionUsable: string;
  vramCeilingLabel: string;
  vramResetAria: string;
  vramResetTitle: string;
  vramSliderAria: string;
  contextWindowLabel: string;
  kvPrecisionLabel: string;
  kvQ8Title: string;
  fitBreakdownAria: string;
  appleSysctlToggle: string;
  appleSysctlCopyAria: string;
  commonCopy: string;
  commonCopied: string;
  hideIncompatible: string;

  // Module 2: TaskRouterSection
  routerTitle: string;
  routerSubtitlePre: string;
  routerSubtitleMid: string;
  routerSubtitlePost: string;
  routerPresetLabel: string;
  routerAllBalancedOption: string;
  routerCustomDomainsOption: string;
  routerAccVsSpeedLabel: string;
  routerAccVsSpeedReadout: string;
  routerAccSliderAria: string;
  routerDomainsGroupAria: string;
  routerAllDomainsBtn: string;
  routerFoundry80gRef: string;
  routerConsumer16gRef: string;
  routerEmptyPre: string;
  routerEmptyStrong: string;
  routerEmptyPost: string;
  podiumRank1Title: string;
  podiumRank1Sub: string;
  podiumRank2Title: string;
  podiumRank2Sub: string;
  podiumRank3Title: string;
  podiumRank3Sub: string;
  podiumZeroHallucShort: string;
  podiumDomainScore: string;
  podiumDecodeSpeed: string;
  podiumEstRoofline: string;
  podiumRouterIndex: string;
  podiumScorePerGb: string;
  podiumRequiredVram: string;
  podiumUsableSuffix: string;
  podiumVramMeterAria: string;
  btnOneClickConfig: string;
  btnCompare: string;
  btnSelected: string;
  btnInCompare: string;
  ariaAddCompare: string;
  ariaRemoveCompare: string;

  // Module 3: ParetoScatterPlot
  paretoTitle: string;
  paretoSubtitlePre: string;
  paretoSubtitleMid: string;
  paretoSubtitleZeroHalluc: string;
  paretoSubtitlePost: string;
  paretoSubtitleKeyHint: string;
  paretoYMetricAria: string;
  paretoMetricRouterBench: string;
  paretoMetricPrecision: string;
  paretoIncludeOffload: string;
  paretoQuarantinedCount: string;
  paretoLegendAria: string;
  paretoLegendDoubleRing: string;
  paretoSvgAria: string;
  paretoXAxisTitle: string;
  paretoYAxisRouter: string;
  paretoYAxisPrecision: string;
  paretoCeilingLabel: string;
  paretoNodeAria: string;
  paretoNodeLeaderTag: string;
  paretoNodeZeroHallucTag: string;
  paretoNodeOffloadTag: string;
  paretoInspectedAria: string;
  paretoBadgeOptimal: string;
  paretoBadgeOffloadQuarantined: string;
  paretoMetaVram: string;
  paretoMetaSpeed: string;
  paretoMetaTier: string;

  // Module 4: LeaderboardMatrix
  lbTitle: string;
  lbShowingPre: string;
  lbShowingOf: string;
  lbShowingMid: string;
  lbShowingPost: string;
  lbTablistAria: string;
  lbTabLeaderboard: string;
  lbTabMatrix: string;
  lbTabMultimodal: string;
  lbSearchLabel: string;
  lbSearchPlaceholder: string;
  lbClearSearchAria: string;
  lbModalityAria: string;
  lbModalityAll: string;
  lbModalityDit: string;
  lbZeroHallucOnly: string;
  lbLicenseAria: string;
  lbAllLicenses: string;
  lbColModel: string;
  lbColVramFit: string;
  lbColParamsQuant: string;
  lbColPrecision: string;
  lbColHalluc: string;
  lbColRouterBench: string;
  lbColDecodeSpeed: string;
  lbColLicense: string;
  lbColActions: string;
  lbEmptyPre: string;
  lbOpenHubAria: string;
  lbReqBaseReadout: string;
  lbQuarantinedTitle: string;
  lbQuarantinedBadge: string;
  lbEstNativeReadout: string;
  lbRooflineEst: string;
  lbBtnConfigShort: string;
  lbCopyConfigAria: string;
  matrixScaleTitle: string;
  matrixLegendChampion: string;
  matrixColIndex: string;
  matrixEmpty: string;
  matrixChampionAria: string;
  matrixCellChampionSuffix: string;

  // Module 5a: ComparisonDrawer
  cmpDockAria: string;
  cmpDockLabel: string;
  cmpBtnClear: string;
  cmpBtnOpenRadar: string;
  cmpBtnPickOneMore: string;
  cmpModalTitle: string;
  cmpModalSubtitle: string;
  cmpCloseAria: string;
  cmpNeedTwoPre: string;
  cmpNeedTwoStrong: string;
  cmpNeedTwoPost: string;
  cmpRadarAria: string;
  cmpColDimension: string;
  cmpRowFitStatus: string;
  cmpRowReqVramDelta: string;
  cmpRowParamsQuant: string;
  cmpRowPrecision: string;
  cmpRowHallucRate: string;
  cmpRowRouterIndex: string;
  cmpRowDecodeThroughput: string;
  cmpEstSuffix: string;
  dashSolid: string;
  dashDashed: string;
  dashDashDot: string;
  dashDotted: string;

  // Module 5b: ConfigCopyModal
  cfgModalTitle: string;
  cfgAutoInjectedQ8: string;
  cfgCloseAria: string;
  cfgFormatTablistAria: string;
  cfgCopyBtn: string;
  cfgCopiedBtn: string;
  cfgMetaModelTag: string;
  cfgMetaAbliteration: string;
  cfgMetaLicense: string;
  cfgMetaTruthGate: string;
  cfgTruthPass: string;
  cfgInspectHub: string;
  cfgCopiedAnnouncement: string;

  // Module 6: MultimodalSuite & MultimodalAbLightbox
  mmTitle: string;
  mmSubtitlePre: string;
  mmSubtitlePost: string;
  mmLaunchLightbox: string;
  mmGatePrefix: string;
  mmStepsUnit: string;
  mmAvgRender: string;
  mmPeakVram: string;
  mmVlmCtrl: string;
  mmCopyRun: string;
  mmCopyRunAria: string;
  mmPromptGroupAria: string;
  mmImgAlt: string;
  mmInspectCardAria: string;
  mmAbLoupeBtn: string;
  mmSeedLabel: string;
  mmRgbaAlpha: string;
  mmFallbackFrameAria: string;
  mmCtaTitlePre: string;
  mmCtaBodyPre: string;
  mmCtaBodyMid1: string;
  mmCtaBodyMid2: string;
  mmCtaBodyMid3: string;
  mmCtaBodyPost: string;
  mmCtaFiveGate: string;
  mmCtaZeroSsl: string;
  mmCtaCopyCli: string;
  mmCtaCopyCliAria: string;
  mmCtaPrGuide: string;
  lbxTitle: string;
  lbxPromptMeta: string;
  lbxSeedMeta: string;
  lbxSyncLoupeBtn: string;
  lbxCheckerBtn: string;
  lbxCopyPromptBtn: string;
  lbxCopiedSeedBtn: string;
  lbxCloseAria: string;
  lbxSharedPromptLabel: string;
  lbxLeftEngineA: string;
  lbxRightEngineB: string;
  lbxSplitCurtainLabel: string;
  lbxSplitSliderAria: string;
  lbxSvgAria: string;
  lbxLoupeAria: string;
  lbxAlphaSuffix: string;
  lbxSyncCoordTitle: string;
  lbxLoupeX: string;
  lbxLoupeY: string;
  lbxDeterministicPromptTitle: string;

  // Footer
  footerMeta: string;
  footerShortcutsLabel: string;
  footerShortcutSearch: string;
  footerShortcutCompare: string;
  footerShortcutDismiss: string;
  footerGithubRepo: string;
}
