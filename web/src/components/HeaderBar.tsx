import { useState } from 'react';
import {
  Activity,
  Check,
  ExternalLink,
  GitCompare,
  Link2,
  Moon,
  Sun,
} from 'lucide-react';
import type { CanonicalBundleV2 } from '../types/benchmark';

interface HeaderBarProps {
  bundle: CanonicalBundleV2;
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
  compareCount: number;
  onOpenCompare: () => void;
}

export function HeaderBar({
  bundle,
  theme,
  onToggleTheme,
  compareCount,
  onOpenCompare,
}: HeaderBarProps) {
  const [copiedLink, setCopiedLink] = useState(false);

  const handleCopyShareUrl = async () => {
    if (typeof window === 'undefined') return;
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopiedLink(true);
      window.setTimeout(() => setCopiedLink(false), 2000);
    } catch {
      // Clipboard fallback ignored cleanly in restricted test sandboxes
    }
  };

  const { summary } = bundle;

  return (
    <header className="border-b border-hairline surface-1">
      <div className="mx-auto flex max-w-[1440px] flex-col gap-4 px-4 py-4 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-md border border-hairline surface-2 px-2 py-0.5 font-mono text-xs font-semibold ink-secondary">
              <Activity className="h-3.5 w-3.5 text-[#009E73]" aria-hidden="true" />
              <span>SCHEMA v{bundle.schema_version}</span>
            </span>
            <span className="font-mono text-xs ink-muted tabular-nums">
              {summary.total_ollama_repos} Hub Repos &middot;{' '}
              {summary.total_images_tested} Tested Images &middot;{' '}
              {summary.total_official_runs + summary.total_community_runs} Verified Runs
            </span>
          </div>
          <h1 className="text-xl font-bold tracking-tight ink-primary sm:text-2xl">
            Ollama Uncensored LLM &amp; Multimodal GPU Observatory
          </h1>
          <p className="max-w-[65ch] text-xs ink-secondary sm:text-sm">
            Deterministic VRAM &amp; KV-cache sizing, {summary.total_routerbench_models}&times;{summary.total_routerbench_scenarios}{' '}
            RouterBench task routing, hardware-quarantined Pareto speed frontiers, and 1024&times;1024 DiT A/B inspection.
          </p>
        </div>

        <nav
          aria-label="Observatory quick actions and external links"
          className="flex flex-wrap items-center gap-2"
        >
          <a
            href="#task-router"
            className="tactile-btn rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            Task Router
          </a>
          <a
            href="#pareto-frontier"
            className="tactile-btn rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            Pareto Plot
          </a>
          <a
            href="#leaderboard-matrix"
            className="tactile-btn rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            Leaderboard &amp; Matrix
          </a>
          <a
            href="#multimodal-suite"
            className="tactile-btn rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            1024&times;1024 Suite
          </a>

          <button
            type="button"
            onClick={onOpenCompare}
            className="tactile-btn inline-flex items-center gap-1.5 rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-semibold ink-primary hover:surface-3"
            aria-label={`Open model comparison drawer (${compareCount} selected, shortcut C)`}
          >
            <GitCompare className="h-3.5 w-3.5 text-[#56B4E9]" aria-hidden="true" />
            <span className="tabular-nums">Compare ({compareCount})</span>
            <kbd className="hidden rounded border border-hairline surface-1 px-1 text-[11px] font-mono ink-muted sm:inline">
              C
            </kbd>
          </button>

          <button
            type="button"
            onClick={handleCopyShareUrl}
            className="tactile-btn inline-flex items-center gap-1.5 rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-semibold ink-primary hover:surface-3"
            aria-label="Copy shareable URL with current GPU and filter configuration"
          >
            {copiedLink ? (
              <>
                <Check className="h-3.5 w-3.5 text-[#009E73]" aria-hidden="true" />
                <span>URL Copied</span>
              </>
            ) : (
              <>
                <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Share State</span>
              </>
            )}
          </button>

          <a
            href={bundle.hub_url}
            target="_blank"
            rel="noopener noreferrer"
            className="tactile-btn inline-flex items-center gap-1 rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            <span>Ollama Hub</span>
            <ExternalLink className="h-3 w-3" aria-hidden="true" />
          </a>

          <button
            type="button"
            onClick={onToggleTheme}
            className="tactile-btn inline-flex items-center justify-center rounded-lg border border-hairline surface-2 p-1.5 ink-primary hover:surface-3"
            aria-label={
              theme === 'dark'
                ? 'Switch to Light theme'
                : 'Switch to Dark theme'
            }
            title={
              theme === 'dark'
                ? 'Switch to Light theme'
                : 'Switch to Dark theme'
            }
          >
            {theme === 'dark' ? (
              <Sun className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Moon className="h-4 w-4" aria-hidden="true" />
            )}
          </button>
        </nav>
      </div>
      <div role="status" aria-live="polite" className="sr-only">
        {copiedLink ? 'Shareable observatory URL copied to clipboard.' : ''}
      </div>
    </header>
  );
}
