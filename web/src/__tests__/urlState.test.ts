import { describe, expect, it } from 'vitest';
import {
  DEFAULT_OBSERVATORY_STATE,
  parseUrlState,
  serializeUrlState,
  syncStateToBrowserUrl,
} from '../lib/urlState';

describe('Two-Way URL State Synchronization', () => {
  it('parses all query parameters cleanly and snaps non-standard context lengths', () => {
    const parsed = parseUrlState(
      '?gpu=mac-m4pro-24g&ctx=30000&kv=q8_0&domains=D01_SWE_CODE,D04_MATH_AIME&tab=matrix&model=eriktonon%2Fqwen3-14b-abliterated%3Aq4_k_m&compare=m1,m2,m3,m4,m5&metal88=1&vram=36'
    );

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
    const parsed = parseUrlState(`?gpu=${hugeGpu}&model=${hugeModel}`);

    expect(parsed.gpu).toHaveLength(64);
    expect(parsed.model).toHaveLength(128);

    window.history.replaceState(null, '', '/#observatory');
    syncStateToBrowserUrl({
      ...DEFAULT_OBSERVATORY_STATE,
      gpu: 'rtx4090-24g',
      metal88: true,
    });
    expect(window.location.search).toContain('gpu=rtx4090-24g');
    expect(window.location.hash).toBe('#observatory');
  });

  it('roundtrips serialized state losslessly and falls back cleanly on invalid query params', () => {
    const customState = {
      ...DEFAULT_OBSERVATORY_STATE,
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

    const fallback = parseUrlState('?ctx=-99&kv=bogus&tab=unknown&vram=9999');
    expect(fallback.ctx).toBe(DEFAULT_OBSERVATORY_STATE.ctx);
    expect(fallback.kv).toBe('fp16');
    expect(fallback.tab).toBe('leaderboard');
    expect(fallback.customVramGb).toBeNull();
  });
});
