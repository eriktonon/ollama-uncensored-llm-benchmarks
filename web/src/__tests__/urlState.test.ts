import { beforeEach, describe, expect, it } from 'vitest';
import {
  DEFAULT_OBSERVATORY_STATE,
  parseUrlState,
  resolveInitialUrlState,
  serializeUrlState,
  syncStateToBrowserUrl,
} from '../lib/urlState';
import { LOCALE_STORAGE_KEY } from '../i18n';

describe('Two-Way URL State Synchronization', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '/');
    window.localStorage.clear();
  });

  it('parses all query parameters cleanly including ?lang= and snaps non-standard context lengths', () => {
    const parsed = parseUrlState(
      '?lang=ru&gpu=mac-m4pro-24g&ctx=30000&kv=q8_0&domains=D01_SWE_CODE,D04_MATH_AIME&tab=matrix&model=eriktonon%2Fqwen3-14b-abliterated%3Aq4_k_m&compare=m1,m2,m3,m4,m5&metal88=1&vram=36'
    );

    expect(parsed.lang).toBe('ru');
    expect(parsed.gpu).toBe('mac-m4pro-24g');
    expect(parsed.ctx).toBe(32768);
    expect(parsed.kv).toBe('q8_0');
    expect(parsed.domains).toEqual(['D01_SWE_CODE', 'D04_MATH_AIME']);
    expect(parsed.tab).toBe('matrix');
    expect(parsed.model).toBe('eriktonon/qwen3-14b-abliterated:q4_k_m');
    // Compare list capped at 4 distinct models
    expect(parsed.compare).toEqual(['m1', 'm2', 'm3', 'm4']);
    expect(parsed.metal88).toBe(true);
    expect(parsed.customVramGb).toBe(36);
  });

  it('bounds oversized query parameter string lengths and updates browser URL via URL object', () => {
    const hugeGpu = 'g'.repeat(200);
    const hugeModel = 'm'.repeat(300);
    const parsed = parseUrlState(`?lang=zzzzzz&gpu=${hugeGpu}&model=${hugeModel}`);

    expect(parsed.lang).toBe('en');
    expect(parsed.gpu).toHaveLength(64);
    expect(parsed.model).toHaveLength(128);

    window.history.replaceState(null, '', '/#observatory');
    syncStateToBrowserUrl({
      ...DEFAULT_OBSERVATORY_STATE,
      lang: 'pt',
      gpu: 'rtx4090-24g',
      metal88: true,
    });
    expect(window.location.search).toContain('lang=pt');
    expect(window.location.search).toContain('gpu=rtx4090-24g');
    expect(window.location.hash).toBe('#observatory');
  });

  it('roundtrips serialized state losslessly and resolves ?lang= -> localStorage -> navigator precedence', () => {
    const customState = {
      ...DEFAULT_OBSERVATORY_STATE,
      lang: 'es' as const,
      gpu: 'rtx4090-24g',
      ctx: 65536,
      kv: 'q8_0' as const,
      domains: ['D02_CYBER_RE'],
      tab: 'matrix' as const,
      compare: ['a', 'b'],
    };

    const query = serializeUrlState(customState);
    const roundtripped = parseUrlState(query);
    expect(roundtripped).toEqual(customState);

    window.localStorage.setItem(LOCALE_STORAGE_KEY, 'pt');
    expect(resolveInitialUrlState('').lang).toBe('pt');
    expect(resolveInitialUrlState('?lang=ru').lang).toBe('ru');

    const fallback = parseUrlState(
      '?lang=xx&ctx=-99&kv=bogus&tab=unknown&vram=9999'
    );
    expect(fallback.lang).toBe('en');
    expect(fallback.ctx).toBe(DEFAULT_OBSERVATORY_STATE.ctx);
    expect(fallback.kv).toBe('fp16');
    expect(fallback.tab).toBe('leaderboard');
    expect(fallback.customVramGb).toBeNull();
  });
});
