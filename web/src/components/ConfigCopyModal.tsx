import { useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  ExternalLink,
  ShieldCheck,
  Terminal,
  X,
} from 'lucide-react';
import type { EvaluatedModelV2, KvQuantMode } from '../types/benchmark';
import {
  buildModelConfigSnippets,
  type SnippetFormatId,
} from '../lib/snippets';
import { FitBadge } from './FitBadge';

interface ConfigCopyModalProps {
  evaluatedModel: EvaluatedModelV2 | null;
  selectedCtx: number;
  kvQuant: KvQuantMode;
  onClose: () => void;
}

export function ConfigCopyModal({
  evaluatedModel,
  selectedCtx,
  kvQuant,
  onClose,
}: ConfigCopyModalProps) {
  const [activeFormat, setActiveFormat] = useState<SnippetFormatId>('ollama');
  const [copiedId, setCopiedId] = useState<SnippetFormatId | null>(null);
  const copyButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!evaluatedModel) return;
    copyButtonRef.current?.focus();
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [evaluatedModel, onClose]);

  if (!evaluatedModel) return null;

  const { model } = evaluatedModel;
  const snippets = buildModelConfigSnippets(
    model,
    selectedCtx,
    kvQuant,
    evaluatedModel.fitTier
  );
  const currentSnippet =
    snippets.find((s) => s.id === activeFormat) ?? snippets[0]!;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(currentSnippet.code);
      setCopiedId(currentSnippet.id);
      window.setTimeout(() => setCopiedId(null), 2000);
    } catch {
      // Ignore clipboard failure in non-HTTPS test runners
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="config-modal-title"
        className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-strong surface-1 p-5 sm:p-6 space-y-4"
      >
        <div className="flex items-start justify-between gap-3 border-b border-hairline pb-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <Terminal className="h-4 w-4 text-[#56B4E9]" aria-hidden="true" />
              <h2
                id="config-modal-title"
                className="text-base font-bold tracking-tight ink-primary sm:text-lg"
              >
                1-Click Agent &amp; Runtime Config — {model.short_name}
              </h2>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs ink-secondary tabular-nums">
              <FitBadge fitTier={evaluatedModel.fitTier} compact />
              <span className="font-mono">
                {evaluatedModel.requiredVramGb.toFixed(2)} GB @{' '}
                {Math.round(selectedCtx / 1024)}K ctx
              </span>
              {evaluatedModel.requiresQ8Env && (
                <span className="rounded border border-[#56B4E9] px-1.5 py-0.5 font-mono text-[11px] text-[#56B4E9]">
                  Auto-injected OLLAMA_KV_CACHE_TYPE=q8_0
                </span>
              )}
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close configuration dialog"
            className="tactile-btn rounded-lg border border-hairline surface-2 p-1.5 ink-primary hover:surface-3"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        {/* 5 Format Selector Tabs */}
        <div
          role="tablist"
          aria-label="Agent configuration format"
          className="flex flex-wrap gap-1.5"
        >
          {snippets.map((snip) => {
            const active = snip.id === currentSnippet.id;
            return (
              <button
                key={snip.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setActiveFormat(snip.id)}
                className={`tactile-btn rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                  active
                    ? 'border-[#56B4E9] bg-[#0072B2] text-white'
                    : 'border-hairline surface-2 ink-secondary hover:ink-primary'
                }`}
              >
                {snip.label}
              </button>
            );
          })}
        </div>

        {/* Code Block + Copy Button */}
        <div className="rounded-xl border border-hairline surface-canvas overflow-hidden">
          <div className="flex items-center justify-between border-b border-hairline surface-2 px-3.5 py-2 text-xs">
            <span className="font-mono font-semibold ink-secondary">
              {currentSnippet.filenameHint}
            </span>
            <button
              ref={copyButtonRef}
              type="button"
              onClick={handleCopy}
              className="tactile-btn inline-flex items-center gap-1.5 rounded-md bg-[#009E73] px-3 py-1 text-xs font-semibold text-white hover:bg-[#008561]"
            >
              {copiedId === currentSnippet.id ? (
                <>
                  <Check className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Copied Snippet</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Copy Config</span>
                </>
              )}
            </button>
          </div>
          <pre className="overflow-x-auto p-4 font-mono text-xs leading-relaxed ink-primary">
            <code>{currentSnippet.code}</code>
          </pre>
        </div>

        {/* Model Provenance & Verification Metadata */}
        <div className="grid grid-cols-2 gap-2 rounded-xl border border-hairline surface-2 p-3 text-xs sm:grid-cols-4 tabular-nums">
          <div>
            <div className="text-[11px] ink-muted">Model Tag</div>
            <div className="truncate font-mono font-semibold ink-primary">
              {model.model_id}
            </div>
          </div>
          <div>
            <div className="text-[11px] ink-muted">Abliteration / Header</div>
            <div className="font-mono font-semibold ink-primary">
              {model.abliteration_method}
              {model.think_len_zero_patched ? ' + THINK=0' : ''}
            </div>
          </div>
          <div>
            <div className="text-[11px] ink-muted">SPDX License</div>
            <div className="font-mono font-semibold ink-primary">
              {model.license_spdx} ({model.commercial_use})
            </div>
          </div>
          <div>
            <div className="text-[11px] ink-muted">Truth Gate</div>
            <div className="inline-flex items-center gap-1 font-mono font-semibold text-[#009E73]">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              <span>
                {model.quality.truth_checks_passed}/{model.quality.truth_checks_total} Pass
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center justify-between pt-1 text-xs">
          <a
            href={model.hub_url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 font-semibold text-[#56B4E9] hover:underline"
          >
            <span>Inspect Manifest on Ollama Hub</span>
            <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
          <div role="status" aria-live="polite" className="font-mono text-[#009E73]">
            {copiedId ? 'Configuration copied to clipboard.' : ''}
          </div>
        </div>
      </div>
    </div>
  );
}

export default ConfigCopyModal;
