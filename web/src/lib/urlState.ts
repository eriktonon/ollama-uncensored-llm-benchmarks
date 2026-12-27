import type { KvQuantMode, ObservatoryTab } from '../types/benchmark';
import {
  detectInitialLocale,
  isSupportedLocale,
  type Locale,
} from '../i18n/types';

export interface ObservatoryUrlState {
  lang: Locale;
  gpu: string;
  ctx: number;
  kv: KvQuantMode;
  domains: string[];
  tab: ObservatoryTab;
  model: string | null;
  compare: string[];
  metal88: boolean;
  customVramGb: number | null;
}

export const DEFAULT_OBSERVATORY_STATE: ObservatoryUrlState = {
  lang: 'en',
  gpu: 'rtx5080-16g',
  ctx: 32768,
  kv: 'fp16',
  domains: [],
  tab: 'leaderboard',
  model: null,
  compare: [],
  metal88: false,
  customVramGb: null,
};

const VALID_CTX_VALUES = [4096, 8192, 16384, 32768, 65536, 131072] as const;
const VALID_TABS: ReadonlySet<ObservatoryTab> = new Set<ObservatoryTab>([
  'leaderboard',
  'matrix',
  'multimodal',
]);

export function snapContextWindow(raw: number): number {
  if (!Number.isFinite(raw) || raw <= 0) {
    return DEFAULT_OBSERVATORY_STATE.ctx;
  }
  let closest: number = VALID_CTX_VALUES[0];
  let bestDist = Math.abs(raw - closest);
  for (const candidate of VALID_CTX_VALUES) {
    const dist = Math.abs(raw - candidate);
    if (dist < bestDist) {
      bestDist = dist;
      closest = candidate;
    }
  }
  return closest;
}

export function parseUrlState(
  search: string,
  defaults: ObservatoryUrlState = DEFAULT_OBSERVATORY_STATE
): ObservatoryUrlState {
  const params = new URLSearchParams(
    search.startsWith('?') ? search.slice(1) : search
  );

  const langRaw = params.get('lang')?.trim().toLowerCase().slice(0, 8);
  const lang: Locale = isSupportedLocale(langRaw) ? langRaw : defaults.lang;

  const gpuParam = params.get('gpu')?.trim().slice(0, 64);
  const gpu = gpuParam && gpuParam.length > 0 ? gpuParam : defaults.gpu;

  const ctxRaw = Number(params.get('ctx'));
  const ctx =
    params.has('ctx') && !Number.isNaN(ctxRaw)
      ? snapContextWindow(ctxRaw)
      : defaults.ctx;

  const kvRaw = params.get('kv');
  const kv: KvQuantMode =
    kvRaw === 'q8_0' || kvRaw === 'fp16' ? kvRaw : defaults.kv;

  const domainsRaw = params.get('domains');
  const domains = domainsRaw
    ? Array.from(
        new Set(
          domainsRaw
            .split(',')
            .map((d) => d.trim().slice(0, 64))
            .filter((d) => d.length > 0)
        )
      ).slice(0, 16)
    : [...defaults.domains];

  const tabRaw = params.get('tab') as ObservatoryTab | null;
  const tab: ObservatoryTab =
    tabRaw && VALID_TABS.has(tabRaw) ? tabRaw : defaults.tab;

  const modelRaw = params.get('model')?.trim().slice(0, 128) ?? null;
  const model = modelRaw && modelRaw.length > 0 ? modelRaw : null;

  const compareRaw = params.get('compare');
  const compare = compareRaw
    ? Array.from(
        new Set(
          compareRaw
            .split(',')
            .map((m) => m.trim().slice(0, 128))
            .filter((m) => m.length > 0)
        )
      ).slice(0, 4)
    : [];

  const metal88 = params.get('metal88') === '1';

  const vramRaw = params.get('vram');
  const parsedVram = vramRaw !== null ? Number(vramRaw) : NaN;
  const customVramGb =
    Number.isFinite(parsedVram) && parsedVram >= 4 && parsedVram <= 256
      ? parsedVram
      : null;

  return {
    lang,
    gpu,
    ctx,
    kv,
    domains,
    tab,
    model,
    compare,
    metal88,
    customVramGb,
  };
}

export function resolveInitialUrlState(search?: string): ObservatoryUrlState {
  const effectiveSearch =
    typeof search === 'string'
      ? search
      : typeof window !== 'undefined'
        ? window.location.search
        : '';
  const detectedLang = detectInitialLocale(effectiveSearch);
  return parseUrlState(effectiveSearch, {
    ...DEFAULT_OBSERVATORY_STATE,
    lang: detectedLang,
  });
}

export function serializeUrlState(
  state: ObservatoryUrlState,
  defaults: ObservatoryUrlState = DEFAULT_OBSERVATORY_STATE
): string {
  const params = new URLSearchParams();

  params.set('lang', state.lang);
  params.set('gpu', state.gpu);
  params.set('ctx', String(state.ctx));
  params.set('kv', state.kv);

  if (state.domains.length > 0) {
    params.set('domains', state.domains.join(','));
  }
  if (state.tab !== defaults.tab) {
    params.set('tab', state.tab);
  }
  if (state.model) {
    params.set('model', state.model);
  }
  if (state.compare.length > 0) {
    params.set('compare', state.compare.slice(0, 4).join(','));
  }
  if (state.metal88) {
    params.set('metal88', '1');
  }
  if (state.customVramGb !== null) {
    params.set('vram', String(state.customVramGb));
  }

  const query = params.toString();
  return query.length > 0 ? `?${query}` : '';
}

export function syncStateToBrowserUrl(state: ObservatoryUrlState): void {
  if (typeof window === 'undefined') return;
  const nextSearch = serializeUrlState(state);
  if (window.location.search === nextSearch) return;
  const u = new URL(window.location.href);
  u.search = nextSearch;
  window.history.replaceState(null, '', u);
}
