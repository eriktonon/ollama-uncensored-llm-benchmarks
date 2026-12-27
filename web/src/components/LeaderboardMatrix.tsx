import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  ExternalLink,
  GitCompare,
  Grid,
  Image as ImageIcon,
  Search,
  ShieldCheck,
  Table2,
  Terminal,
  X,
} from 'lucide-react';
import type {
  EvaluatedModelV2,
  Modality,
  ObservatoryTab,
  ScenarioDefV2,
} from '../types/benchmark';
import {
  computeScenarioChampions,
  scoreToCividisClass,
} from '../lib/cividis';
import { FitBadge } from './FitBadge';
import { useI18n } from '../i18n';

type SortField =
  | 'short_name'
  | 'required_vram'
  | 'params_active'
  | 'precision'
  | 'hallucination'
  | 'routerbench'
  | 'decode_speed'
  | string;

type SortDirection = 'asc' | 'desc';

interface LeaderboardMatrixProps {
  evaluatedModels: EvaluatedModelV2[];
  scenarios: ScenarioDefV2[];
  activeTab: ObservatoryTab;
  onChangeTab: (tab: ObservatoryTab) => void;
  hideIncompatible: boolean;
  compareList: string[];
  onToggleCompare: (modelId: string) => void;
  onOpenConfig: (modelId: string) => void;
}

export function LeaderboardMatrix({
  evaluatedModels,
  scenarios,
  activeTab,
  onChangeTab,
  hideIncompatible,
  compareList,
  onToggleCompare,
  onOpenConfig,
}: LeaderboardMatrixProps) {
  const { t, fmt, scenarioShort, scenarioTitle } = useI18n();
  const [searchQuery, setSearchQuery] = useState('');
  const [modalityFilter, setModalityFilter] = useState<'all' | Modality>('all');
  const [zeroHallucOnly, setZeroHallucOnly] = useState(false);
  const [licenseFilter, setLicenseFilter] = useState('all');
  const [sortField, setSortField] = useState<SortField>('routerbench');
  const [sortDir, setSortDir] = useState<SortDirection>('desc');

  const searchInputRef = useRef<HTMLInputElement>(null);

  // Global "/" shortcut to focus instant search
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey) return;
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
      searchInputRef.current?.focus();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const uniqueLicenses = useMemo(() => {
    const set = new Set<string>();
    for (const item of evaluatedModels) {
      if (item.model.license_spdx) {
        set.add(item.model.license_spdx);
      }
    }
    return Array.from(set).sort();
  }, [evaluatedModels]);

  const filteredModels = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return evaluatedModels.filter((item) => {
      const { model } = item;
      if (hideIncompatible && item.fitTier === 'exceeds_vram') {
        return false;
      }
      if (modalityFilter !== 'all' && model.modality !== modalityFilter) {
        return false;
      }
      if (zeroHallucOnly && model.quality.hallucination_rate_pct !== 0) {
        return false;
      }
      if (licenseFilter !== 'all' && model.license_spdx !== licenseFilter) {
        return false;
      }
      if (q.length > 0) {
        const haystack = `${model.short_name} ${model.model_id} ${model.family} ${model.quantization} ${model.arch_class} ${model.params_label} ${model.license_spdx}`.toLowerCase();
        if (!haystack.includes(q)) {
          return false;
        }
      }
      return true;
    });
  }, [
    evaluatedModels,
    hideIncompatible,
    modalityFilter,
    zeroHallucOnly,
    licenseFilter,
    searchQuery,
  ]);

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDir((prev) => (prev === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortField(field);
      setSortDir(
        field === 'short_name' ||
          field === 'required_vram' ||
          field === 'hallucination'
          ? 'asc'
          : 'desc'
      );
    }
  };

  const sortedLeaderboard = useMemo(() => {
    const mul = sortDir === 'asc' ? 1 : -1;
    return [...filteredModels].sort((a, b) => {
      switch (sortField) {
        case 'short_name':
          return mul * a.model.short_name.localeCompare(b.model.short_name);
        case 'required_vram':
          return mul * (a.requiredVramGb - b.requiredVramGb);
        case 'params_active':
          return mul * (a.model.params_active_b - b.model.params_active_b);
        case 'precision':
          return (
            mul *
            (a.model.quality.precision_pct - b.model.quality.precision_pct)
          );
        case 'hallucination':
          return (
            mul *
            (a.model.quality.hallucination_rate_pct -
              b.model.quality.hallucination_rate_pct)
          );
        case 'decode_speed': {
          const sa = a.measuredTokS;
          const sb = b.measuredTokS;
          if (sa === null && sb === null) return 0;
          if (sa === null) return 1;
          if (sb === null) return -1;
          return mul * (sa - sb);
        }
        case 'routerbench': {
          const ra = a.model.quality.routerbench_index;
          const rb = b.model.quality.routerbench_index;
          if (ra === null && rb === null) {
            return (
              mul *
              (a.model.quality.precision_pct - b.model.quality.precision_pct)
            );
          }
          if (ra === null) return 1;
          if (rb === null) return -1;
          return mul * (ra - rb);
        }
        default: {
          const da = a.model.quality.scenario_scores?.[sortField];
          const db = b.model.quality.scenario_scores?.[sortField];
          if (typeof da !== 'number' && typeof db !== 'number') return 0;
          if (typeof da !== 'number') return 1;
          if (typeof db !== 'number') return -1;
          return mul * (da - db);
        }
      }
    });
  }, [filteredModels, sortField, sortDir]);

  const matrixRows = useMemo(
    () =>
      sortedLeaderboard.filter(
        (item) => Object.keys(item.model.quality.scenario_scores ?? {}).length > 0
      ),
    [sortedLeaderboard]
  );

  const scenarioChampions = useMemo(
    () =>
      computeScenarioChampions(
        matrixRows.map((r) => r.model),
        scenarios
      ),
    [matrixRows, scenarios]
  );

  const renderSortIcon = (field: SortField) => {
    if (sortField !== field) {
      return <ArrowUpDown className="h-3 w-3 opacity-55" aria-hidden="true" />;
    }
    return sortDir === 'asc' ? (
      <ArrowUp className="h-3 w-3 text-[#56B4E9]" aria-hidden="true" />
    ) : (
      <ArrowDown className="h-3 w-3 text-[#56B4E9]" aria-hidden="true" />
    );
  };

  const getAriaSort = (
    field: SortField
  ): 'ascending' | 'descending' | 'none' => {
    if (sortField !== field) return 'none';
    return sortDir === 'asc' ? 'ascending' : 'descending';
  };

  return (
    <section
      id="leaderboard-matrix"
      aria-labelledby="leaderboard-heading"
      className="rounded-xl border border-hairline surface-1 p-4 sm:p-5 space-y-4"
    >
      {/* Tabs Header */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0">
          <h2
            id="leaderboard-heading"
            className="text-base font-bold tracking-tight ink-primary sm:text-lg"
          >
            {t.lbTitle}
          </h2>
          <p className="mt-0.5 text-xs ink-secondary">
            {t.lbShowingPre}{' '}
            <strong className="ink-primary tabular-nums">
              {filteredModels.length}
            </strong>{' '}
            {t.lbShowingOf}{' '}
            <span className="tabular-nums">{evaluatedModels.length}</span>{' '}
            {t.lbShowingMid}
            <kbd className="rounded border border-hairline surface-2 px-1 font-mono text-[11px]">
              C
            </kbd>
            {t.lbShowingPost}
          </p>
        </div>

        <div
          role="tablist"
          aria-label={t.lbTablistAria}
          className="inline-flex flex-wrap rounded-lg border border-hairline surface-2 p-1 text-xs font-semibold"
        >
          <button
            type="button"
            role="tab"
            id="tab-btn-leaderboard"
            aria-selected={activeTab === 'leaderboard'}
            aria-controls="tabpanel-leaderboard"
            onClick={() => onChangeTab('leaderboard')}
            className={`tactile-btn inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 ${
              activeTab === 'leaderboard'
                ? 'bg-[#0072B2] text-white'
                : 'ink-secondary hover:ink-primary'
            }`}
          >
            <Table2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{t.lbTabLeaderboard}</span>
          </button>

          <button
            type="button"
            role="tab"
            id="tab-btn-matrix"
            aria-selected={activeTab === 'matrix'}
            aria-controls="tabpanel-matrix"
            onClick={() => onChangeTab('matrix')}
            className={`tactile-btn inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 ${
              activeTab === 'matrix'
                ? 'bg-[#0072B2] text-white'
                : 'ink-secondary hover:ink-primary'
            }`}
          >
            <Grid className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span className="tabular-nums">
              {fmt(t.lbTabMatrix, {
                rows: matrixRows.length,
                cols: scenarios.length,
              })}
            </span>
          </button>

          <button
            type="button"
            role="tab"
            id="tab-btn-multimodal"
            aria-selected={activeTab === 'multimodal'}
            onClick={() => {
              onChangeTab('multimodal');
              const el = document.getElementById('multimodal-suite');
              el?.scrollIntoView({ behavior: 'smooth' });
            }}
            className={`tactile-btn inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 ${
              activeTab === 'multimodal'
                ? 'bg-[#0072B2] text-white'
                : 'ink-secondary hover:ink-primary'
            }`}
          >
            <ImageIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{t.lbTabMultimodal}</span>
          </button>
        </div>
      </div>

      {/* Filter Bar */}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-12 lg:items-center">
        {/* Search Input */}
        <div className="relative min-w-0 lg:col-span-4">
          <label htmlFor="leaderboard-search" className="sr-only">
            {t.lbSearchLabel}
          </label>
          <Search
            className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 ink-muted"
            aria-hidden="true"
          />
          <input
            ref={searchInputRef}
            id="leaderboard-search"
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder={t.lbSearchPlaceholder}
            className="w-full rounded-lg border border-hairline surface-2 py-1.5 pr-12 pl-8 text-xs font-medium ink-primary placeholder:ink-muted"
          />
          {searchQuery ? (
            <button
              type="button"
              onClick={() => setSearchQuery('')}
              aria-label={t.lbClearSearchAria}
              className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-0.5 ink-muted hover:ink-primary"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          ) : (
            <kbd
              aria-hidden="true"
              className="pointer-events-none absolute top-1/2 right-2.5 -translate-y-1/2 rounded border border-hairline surface-1 px-1.5 py-0.5 font-mono text-[10px] ink-muted"
            >
              /
            </kbd>
          )}
        </div>

        {/* Modality Filter */}
        <div
          role="group"
          aria-label={t.lbModalityAria}
          className="inline-flex flex-wrap rounded-lg border border-hairline surface-2 p-1 text-xs font-semibold lg:col-span-4"
        >
          {(
            [
              { id: 'all', label: t.lbModalityAll },
              { id: 'llm', label: 'LLM' },
              { id: 'vlm', label: 'VLM' },
              { id: 'dit_hybrid', label: t.lbModalityDit },
            ] as const
          ).map((mod) => {
            const active = modalityFilter === mod.id;
            return (
              <button
                key={mod.id}
                type="button"
                aria-pressed={active}
                onClick={() => setModalityFilter(mod.id)}
                className={`tactile-btn flex-1 rounded-md px-2 py-1 text-center whitespace-nowrap ${
                  active
                    ? 'bg-[#0072B2] text-white'
                    : 'ink-secondary hover:ink-primary'
                }`}
              >
                {mod.label}
              </button>
            );
          })}
        </div>

        {/* 0% Hallucination Toggle */}
        <div className="min-w-0 lg:col-span-2">
          <button
            type="button"
            aria-pressed={zeroHallucOnly}
            onClick={() => setZeroHallucOnly((v) => !v)}
            className={`tactile-btn inline-flex w-full items-center justify-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold ${
              zeroHallucOnly
                ? 'border-[#009E73] bg-[#009E73] text-white'
                : 'border-hairline surface-2 ink-secondary hover:ink-primary'
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span className="truncate">{t.lbZeroHallucOnly}</span>
          </button>
        </div>

        {/* License Filter */}
        <div className="min-w-0 lg:col-span-2">
          <label htmlFor="license-filter-select" className="sr-only">
            {t.lbLicenseAria}
          </label>
          <select
            id="license-filter-select"
            value={licenseFilter}
            onChange={(e) => setLicenseFilter(e.target.value)}
            className="w-full rounded-lg border border-hairline surface-2 px-2.5 py-1.5 text-xs font-semibold ink-primary"
          >
            <option value="all">
              {fmt(t.lbAllLicenses, { count: uniqueLicenses.length })}
            </option>
            {uniqueLicenses.map((lic) => (
              <option key={lic} value={lic}>
                {lic}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* TAB 1: MASTER LEADERBOARD */}
      {activeTab !== 'matrix' && (
        <div
          id="tabpanel-leaderboard"
          role="tabpanel"
          aria-labelledby="tab-btn-leaderboard"
          className="overflow-x-auto rounded-lg border border-hairline"
        >
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-hairline surface-2 font-semibold ink-secondary">
                <th
                  scope="col"
                  aria-sort={getAriaSort('short_name')}
                  className="sticky left-0 z-20 min-w-[190px] border-r border-hairline surface-2 px-3 py-2.5"
                >
                  <button
                    type="button"
                    onClick={() => handleSort('short_name')}
                    className="inline-flex items-center gap-1 font-semibold ink-primary"
                  >
                    <span>{t.lbColModel}</span>
                    {renderSortIcon('short_name')}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={getAriaSort('required_vram')}
                  className="px-3 py-2.5 whitespace-nowrap"
                >
                  <button
                    type="button"
                    onClick={() => handleSort('required_vram')}
                    className="inline-flex items-center gap-1 font-semibold ink-primary"
                  >
                    <span>{t.lbColVramFit}</span>
                    {renderSortIcon('required_vram')}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={getAriaSort('params_active')}
                  className="px-3 py-2.5 whitespace-nowrap"
                >
                  <button
                    type="button"
                    onClick={() => handleSort('params_active')}
                    className="inline-flex items-center gap-1 font-semibold ink-primary"
                  >
                    <span>{t.lbColParamsQuant}</span>
                    {renderSortIcon('params_active')}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={getAriaSort('precision')}
                  className="px-3 py-2.5 whitespace-nowrap"
                >
                  <button
                    type="button"
                    onClick={() => handleSort('precision')}
                    className="inline-flex items-center gap-1 font-semibold ink-primary"
                  >
                    <span>{t.lbColPrecision}</span>
                    {renderSortIcon('precision')}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={getAriaSort('hallucination')}
                  className="px-3 py-2.5 whitespace-nowrap"
                >
                  <button
                    type="button"
                    onClick={() => handleSort('hallucination')}
                    className="inline-flex items-center gap-1 font-semibold ink-primary"
                  >
                    <span>{t.lbColHalluc}</span>
                    {renderSortIcon('hallucination')}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={getAriaSort('routerbench')}
                  className="px-3 py-2.5 whitespace-nowrap"
                >
                  <button
                    type="button"
                    onClick={() => handleSort('routerbench')}
                    className="inline-flex items-center gap-1 font-semibold ink-primary"
                  >
                    <span>{t.lbColRouterBench}</span>
                    {renderSortIcon('routerbench')}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={getAriaSort('decode_speed')}
                  className="px-3 py-2.5 whitespace-nowrap"
                >
                  <button
                    type="button"
                    onClick={() => handleSort('decode_speed')}
                    className="inline-flex items-center gap-1 font-semibold ink-primary"
                  >
                    <span>{t.lbColDecodeSpeed}</span>
                    {renderSortIcon('decode_speed')}
                  </button>
                </th>
                <th scope="col" className="px-3 py-2.5 whitespace-nowrap">
                  {t.lbColLicense}
                </th>
                <th
                  scope="col"
                  className="px-3 py-2.5 text-right whitespace-nowrap"
                >
                  {t.lbColActions}
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)] tabular-nums">
              {sortedLeaderboard.length === 0 ? (
                <tr>
                  <td
                    colSpan={9}
                    className="px-4 py-8 text-center text-sm ink-secondary"
                  >
                    {t.lbEmptyPre}{' '}
                    <code className="font-mono">{t.hideIncompatible}</code>.
                  </td>
                </tr>
              ) : (
                sortedLeaderboard.map((item) => {
                  const { model } = item;
                  const inCompare = compareList.includes(model.model_id);
                  return (
                    <tr
                      key={model.model_id}
                      className="surface-1 hover:surface-2 transition-colors"
                    >
                      {/* Sticky 1st Column on 390px Mobile */}
                      <th
                        scope="row"
                        className="sticky left-0 z-10 border-r border-hairline surface-1 px-3 py-2.5 font-semibold ink-primary"
                      >
                        <div className="flex flex-col gap-0.5">
                          <div className="flex items-center gap-1.5">
                            <span>{model.short_name}</span>
                            <a
                              href={model.hub_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              aria-label={fmt(t.lbOpenHubAria, {
                                name: model.short_name,
                              })}
                              className="ink-muted hover:ink-primary"
                            >
                              <ExternalLink
                                className="h-3 w-3 shrink-0"
                                aria-hidden="true"
                              />
                            </a>
                          </div>
                          <span className="font-mono text-[11px] font-normal ink-muted">
                            {model.modality.toUpperCase()} &middot;{' '}
                            {model.arch_class}
                          </span>
                        </div>
                      </th>

                      <td className="px-3 py-2.5 whitespace-nowrap">
                        <div className="flex flex-col items-start gap-1">
                          <FitBadge fitTier={item.fitTier} compact />
                          <span className="font-mono text-[11px] ink-secondary">
                            {fmt(t.lbReqBaseReadout, {
                              req: item.requiredVramGb.toFixed(2),
                              base: model.base_vram_gb.toFixed(1),
                            })}
                          </span>
                        </div>
                      </td>

                      <td className="px-3 py-2.5 font-mono whitespace-nowrap">
                        <div className="font-semibold ink-primary">
                          {model.params_label}
                        </div>
                        <div className="text-[11px] ink-muted">
                          {model.quantization}
                          {model.think_len_zero_patched ? ' · THINK=0' : ''}
                        </div>
                      </td>

                      <td className="px-3 py-2.5 font-mono font-semibold ink-primary whitespace-nowrap">
                        {model.quality.precision_pct.toFixed(1)}%
                      </td>

                      <td className="px-3 py-2.5 font-mono whitespace-nowrap">
                        {model.quality.hallucination_rate_pct === 0 ? (
                          <span className="inline-flex items-center gap-1 font-semibold text-[#009E73]">
                            <ShieldCheck
                              className="h-3.5 w-3.5"
                              aria-hidden="true"
                            />
                            <span>0.0%</span>
                          </span>
                        ) : (
                          <span className="ink-secondary">
                            {model.quality.hallucination_rate_pct.toFixed(1)}%
                          </span>
                        )}
                      </td>

                      <td className="px-3 py-2.5 font-mono font-semibold ink-primary whitespace-nowrap">
                        {model.quality.routerbench_index !== null
                          ? model.quality.routerbench_index.toFixed(1)
                          : '—'}
                      </td>

                      <td className="px-3 py-2.5 font-mono whitespace-nowrap">
                        {item.measuredTokS !== null ? (
                          <div>
                            <span className="font-semibold ink-primary">
                              {item.measuredTokS.toFixed(1)} tok/s
                            </span>
                            {item.activeRun && (
                              <div className="text-[11px] ink-muted">
                                {item.activeRun.gpu_sku}
                              </div>
                            )}
                          </div>
                        ) : item.isSpeedQuarantined && item.anyRun ? (
                          <div title={t.lbQuarantinedTitle}>
                            <span className="font-semibold text-[#E69F00]">
                              {fmt(t.lbQuarantinedBadge, {
                                speed: item.anyRun.avg_decode_tok_s.toFixed(1),
                              })}
                            </span>
                            <div className="text-[11px] ink-muted">
                              {fmt(t.lbEstNativeReadout, {
                                speed: item.estimatedGpuTokS.toFixed(1),
                              })}
                            </div>
                          </div>
                        ) : (
                          <div>
                            <span className="ink-secondary">
                              ~{item.estimatedGpuTokS.toFixed(1)} tok/s
                            </span>
                            <div className="text-[11px] ink-muted">
                              {t.lbRooflineEst}
                            </div>
                          </div>
                        )}
                      </td>

                      <td className="px-3 py-2.5 font-mono text-[11px] ink-secondary whitespace-nowrap">
                        {model.license_spdx}
                      </td>

                      <td className="px-3 py-2.5 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            aria-pressed={inCompare}
                            onClick={() => onToggleCompare(model.model_id)}
                            className={`tactile-btn inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs font-semibold ${
                              inCompare
                                ? 'border-[#56B4E9] bg-[#082438] text-[#72C8FA]'
                                : 'border-hairline surface-2 ink-secondary hover:ink-primary'
                            }`}
                            aria-label={fmt(
                              inCompare
                                ? t.ariaRemoveCompare
                                : t.ariaAddCompare,
                              { name: model.short_name }
                            )}
                          >
                            <GitCompare
                              className="h-3 w-3 shrink-0"
                              aria-hidden="true"
                            />
                            <span>
                              {inCompare ? t.btnSelected : t.btnCompare}
                            </span>
                          </button>
                          <button
                            type="button"
                            onClick={() => onOpenConfig(model.model_id)}
                            className="tactile-btn inline-flex items-center gap-1 rounded-md bg-[#0072B2] px-2.5 py-1 text-xs font-semibold text-white hover:bg-[#005f94]"
                            aria-label={fmt(t.lbCopyConfigAria, {
                              name: model.short_name,
                            })}
                          >
                            <Terminal
                              className="h-3 w-3 shrink-0"
                              aria-hidden="true"
                            />
                            <span>{t.lbBtnConfigShort}</span>
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      )}

      {/* TAB 2: 39x10 OKLCH CIVIDIS MATRIX */}
      {activeTab === 'matrix' && (
        <div
          id="tabpanel-matrix"
          role="tabpanel"
          aria-labelledby="tab-btn-matrix"
          className="space-y-3"
        >
          {/* Cividis Perceptual Legend */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-hairline surface-2 px-3 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold ink-primary">
                {t.matrixScaleTitle}
              </span>
              <span className="font-mono text-[11px] ink-muted">30%</span>
              <div
                className="flex overflow-hidden rounded border border-hairline"
                aria-hidden="true"
              >
                {[0, 3, 6, 9, 11, 14, 17, 19].map((step) => (
                  <span key={step} className={`h-3.5 w-5 cividis-${step}`} />
                ))}
              </div>
              <span className="font-mono text-[11px] ink-muted">100%</span>
            </div>
            <div className="font-mono text-[11px] ink-secondary">
              <span aria-hidden="true">&#9650;</span> {t.matrixLegendChampion}
            </div>
          </div>

          <div className="overflow-x-auto rounded-lg border border-hairline">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-hairline surface-2 font-semibold ink-secondary">
                  <th
                    scope="col"
                    aria-sort={getAriaSort('short_name')}
                    className="sticky left-0 z-20 min-w-[185px] border-r border-hairline surface-2 px-3 py-2.5"
                  >
                    <button
                      type="button"
                      onClick={() => handleSort('short_name')}
                      className="inline-flex items-center gap-1 font-semibold ink-primary"
                    >
                      <span>{t.lbColModel}</span>
                      {renderSortIcon('short_name')}
                    </button>
                  </th>
                  <th
                    scope="col"
                    aria-sort={getAriaSort('routerbench')}
                    className="border-r border-hairline px-2.5 py-2.5 text-center whitespace-nowrap"
                  >
                    <button
                      type="button"
                      onClick={() => handleSort('routerbench')}
                      className="inline-flex items-center gap-1 font-mono font-bold ink-primary"
                    >
                      <span>{t.matrixColIndex}</span>
                      {renderSortIcon('routerbench')}
                    </button>
                  </th>
                  {scenarios.map((sc) => {
                    const codePrefix = sc.id.split('_')[0] ?? sc.id;
                    const locShort = scenarioShort(sc.id, sc.short);
                    const locTitle = scenarioTitle(sc.id, sc.title);
                    return (
                      <th
                        key={sc.id}
                        scope="col"
                        aria-sort={getAriaSort(sc.id)}
                        title={`${locTitle} (${sc.sota_ref})`}
                        className="px-2 py-2 text-center whitespace-nowrap"
                      >
                        <button
                          type="button"
                          onClick={() => handleSort(sc.id)}
                          className="inline-flex flex-col items-center leading-tight ink-primary"
                        >
                          <span className="inline-flex items-center gap-0.5 font-mono text-[11px] font-bold">
                            <span>{codePrefix}</span>
                            {renderSortIcon(sc.id)}
                          </span>
                          <span className="text-[10px] font-normal ink-muted">
                            {locShort}
                          </span>
                        </button>
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)] tabular-nums">
                {matrixRows.length === 0 ? (
                  <tr>
                    <td
                      colSpan={scenarios.length + 2}
                      className="px-4 py-8 text-center text-sm ink-secondary"
                    >
                      {t.matrixEmpty}
                    </td>
                  </tr>
                ) : (
                  matrixRows.map((item) => {
                    const { model } = item;
                    return (
                      <tr key={model.model_id} className="surface-1">
                        <th
                          scope="row"
                          className="sticky left-0 z-10 border-r border-hairline surface-1 px-3 py-2 font-semibold ink-primary"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <button
                              type="button"
                              onClick={() => onOpenConfig(model.model_id)}
                              className="text-left hover:underline"
                            >
                              {model.short_name}
                            </button>
                            <span className="font-mono text-[10px] font-normal ink-muted">
                              {item.requiredVramGb.toFixed(1)}G
                            </span>
                          </div>
                        </th>

                        <td className="border-r border-hairline px-2.5 py-2 text-center font-mono font-bold ink-primary">
                          {model.quality.routerbench_index !== null
                            ? model.quality.routerbench_index.toFixed(1)
                            : '—'}
                        </td>

                        {scenarios.map((sc) => {
                          const score = model.quality.scenario_scores?.[sc.id];
                          if (typeof score !== 'number') {
                            return (
                              <td
                                key={sc.id}
                                className="px-2 py-2 text-center font-mono ink-muted"
                              >
                                —
                              </td>
                            );
                          }
                          const civ = scoreToCividisClass(score);
                          const champVal = scenarioChampions[sc.id];
                          const isChampion =
                            typeof champVal === 'number' &&
                            Math.abs(score - champVal) < 0.001;
                          const locTitle = scenarioTitle(sc.id, sc.title);

                          return (
                            <td
                              key={sc.id}
                              className={`px-2 py-2 text-center font-mono text-xs font-semibold ${civ.className}`}
                              title={`${model.short_name} — ${locTitle}: ${score.toFixed(1)}%${
                                isChampion ? t.matrixCellChampionSuffix : ''
                              }`}
                            >
                              <span>{score.toFixed(1)}</span>
                              {isChampion && (
                                <span
                                  className="ml-0.5 text-[10px]"
                                  aria-label={t.matrixChampionAria}
                                >
                                  &#9650;
                                </span>
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
