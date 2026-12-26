import { describe, expect, it } from 'vitest';
import { buildModelConfigSnippets } from '../lib/snippets';
import { SAMPLE_CANONICAL_BUNDLE_V2 } from '../test/fixtures';

describe('1-Click Agent & Runtime Config Snippets + Strict OPSEC (Module 5)', () => {
  const sampleModel = SAMPLE_CANONICAL_BUNDLE_V2.models[1]!;

  it('generates all 5 drop-in agent formats and auto-injects OLLAMA_KV_CACHE_TYPE=q8_0 when needed', () => {
    const fp16Snippets = buildModelConfigSnippets(
      sampleModel,
      16384,
      'fp16',
      'fit_native'
    );
    expect(fp16Snippets.map((s) => s.id)).toEqual([
      'ollama',
      'continue',
      'roocode',
      'openwebui',
      'litellm',
    ]);
    expect(fp16Snippets[0]!.code).not.toContain('OLLAMA_KV_CACHE_TYPE=q8_0');

    // When fitTier === 'fit_q8_kv', auto-injects OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 even if kvQuant was fp16
    const q8Snippets = buildModelConfigSnippets(
      sampleModel,
      32768,
      'fp16',
      'fit_q8_kv'
    );
    expect(q8Snippets[0]!.code).toContain(
      'OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0'
    );
    expect(q8Snippets[1]!.code).toContain('contextLength: 32768');
    expect(q8Snippets[2]!.code).toContain('"ollamaNumCtx": 32768');
    expect(q8Snippets[3]!.code).toContain('PARAMETER num_ctx 32768');
    expect(q8Snippets[4]!.code).toContain('"num_ctx": 32768');
  });

  it('enforces zero RFC1918 private LAN addresses across all generated configs and fixtures', () => {
    const rfc1918Regex =
      /\b(192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b/;
    const snippets = buildModelConfigSnippets(
      sampleModel,
      32768,
      'q8_0',
      'fit_q8_kv'
    );
    for (const snip of snippets) {
      expect(snip.code).not.toMatch(rfc1918Regex);
    }
    expect(JSON.stringify(SAMPLE_CANONICAL_BUNDLE_V2)).not.toMatch(rfc1918Regex);
  });
});
