import { useState } from 'react';
import {
  Activity,
  Check,
  ExternalLink,
  GitCompare,
  Globe,
  Link2,
  Moon,
  Sun,
} from 'lucide-react';
import type { CanonicalBundleV2 } from '../types/benchmark';
import { LOCALE_OPTIONS, useI18n } from '../i18n';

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
  const { locale, setLocale, t, fmt } = useI18n();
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
  const totalRuns = summary.total_official_runs + summary.total_community_runs;

  return (
    <header className="border-b border-hairline surface-1">
      <div className="mx-auto flex max-w-[1440px] flex-col gap-4 px-4 py-4 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-md border border-hairline surface-2 px-2 py-0.5 font-mono text-xs font-semibold ink-secondary">
              <Activity
                className="h-3.5 w-3.5 shrink-0 text-[#009E73]"
                aria-hidden="true"
              />
              <span>
                {fmt(t.headerSchemaBadge, { version: bundle.schema_version })}
              </span>
            </span>
            <span className="font-mono text-xs ink-muted tabular-nums">
              {fmt(t.headerSummaryStats, {
                repos: summary.total_ollama_repos,
                images: summary.total_images_tested,
                runs: totalRuns,
              })}
            </span>
          </div>
          <h1 className="text-xl font-bold tracking-tight ink-primary sm:text-2xl">
            {t.headerTitle}
          </h1>
          <p className="max-w-[65ch] text-xs ink-secondary sm:text-sm">
            {fmt(t.headerSubtitle, {
              models: summary.total_routerbench_models,
              scenarios: summary.total_routerbench_scenarios,
            })}
          </p>
        </div>

        <nav
          aria-label={t.headerNavAria}
          className="flex flex-wrap items-center gap-2"
        >
          <a
            href="#task-router"
            className="tactile-btn rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            {t.navTaskRouter}
          </a>
          <a
            href="#pareto-frontier"
            className="tactile-btn rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            {t.navParetoPlot}
          </a>
          <a
            href="#leaderboard-matrix"
            className="tactile-btn rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            {t.navLeaderboardMatrix}
          </a>
          <a
            href="#multimodal-suite"
            className="tactile-btn rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            {t.navMultimodalSuite}
          </a>

          <button
            type="button"
            onClick={onOpenCompare}
            className="tactile-btn inline-flex items-center gap-1.5 rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-semibold ink-primary hover:surface-3"
            aria-label={fmt(t.headerCompareAria, { count: compareCount })}
          >
            <GitCompare
              className="h-3.5 w-3.5 shrink-0 text-[#56B4E9]"
              aria-hidden="true"
            />
            <span className="tabular-nums">
              {fmt(t.headerCompareBtn, { count: compareCount })}
            </span>
            <kbd className="hidden rounded border border-hairline surface-1 px-1 text-[11px] font-mono ink-muted sm:inline">
              C
            </kbd>
          </button>

          <button
            type="button"
            onClick={handleCopyShareUrl}
            className="tactile-btn inline-flex items-center gap-1.5 rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-semibold ink-primary hover:surface-3"
            aria-label={t.headerShareAria}
          >
            {copiedLink ? (
              <>
                <Check
                  className="h-3.5 w-3.5 shrink-0 text-[#009E73]"
                  aria-hidden="true"
                />
                <span>{t.headerUrlCopied}</span>
              </>
            ) : (
              <>
                <Link2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{t.headerShareState}</span>
              </>
            )}
          </button>

          <a
            href={bundle.hub_url}
            target="_blank"
            rel="noopener noreferrer"
            className="tactile-btn inline-flex items-center gap-1 rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-medium ink-secondary hover:ink-primary"
          >
            <span>{t.headerOllamaHub}</span>
            <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
          </a>

          {/* Accessible 4-Locale Segmented Pill Bar (EN | ES | PT | RU — Zero Flag Emojis) */}
          <div
            role="group"
            aria-label={t.langSelectorAria}
            className="inline-flex items-center gap-0.5 rounded-lg border border-hairline surface-2 p-0.5"
          >
            <Globe
              className="mx-1.5 h-3.5 w-3.5 shrink-0 ink-muted"
              aria-hidden="true"
            />
            {LOCALE_OPTIONS.map((opt) => {
              const active = locale === opt.code;
              return (
                <button
                  key={opt.code}
                  type="button"
                  lang={opt.code}
                  aria-pressed={active}
                  aria-label={`${opt.nativeName} (${opt.upper})`}
                  title={opt.nativeName}
                  onClick={() => setLocale(opt.code)}
                  className={`tactile-btn rounded-md px-2 py-1 font-mono text-xs font-bold tracking-tight ${
                    active
                      ? 'bg-[#0072B2] text-white'
                      : 'ink-secondary hover:surface-3 hover:ink-primary'
                  }`}
                >
                  {opt.upper}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            className="tactile-btn inline-flex items-center justify-center rounded-lg border border-hairline surface-2 p-1.5 ink-primary hover:surface-3"
            aria-label={
              theme === 'dark' ? t.themeSwitchToLight : t.themeSwitchToDark
            }
            title={
              theme === 'dark' ? t.themeSwitchToLight : t.themeSwitchToDark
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
        {copiedLink ? t.headerShareLiveAnnouncement : ''}
      </div>
    </header>
  );
}
