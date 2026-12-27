import { useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  EyeOff,
  HardDrive,
  RotateCcw,
  Terminal,
} from 'lucide-react';
import type {
  EvaluatedModelV2,
  GpuSpecV2,
  KvQuantMode,
} from '../types/benchmark';
import {
  APPLE_BOOSTED_WIRED_FACTOR,
  computeUsableVramGb,
  formatAppleSysctlCommand,
  groupGpuPresets,
  type GpuPresetGroup,
} from '../lib/vram';
import { useI18n } from '../i18n';

const CONTEXT_OPTIONS = [
  { tokens: 4096, label: '4K' },
  { tokens: 8192, label: '8K' },
  { tokens: 16384, label: '16K' },
  { tokens: 32768, label: '32K' },
  { tokens: 65536, label: '64K' },
  { tokens: 131072, label: '128K' },
] as const;

const GROUP_ORDER: readonly GpuPresetGroup[] = [
  'NVIDIA Consumer',
  'Apple Unified Memory',
  'AMD ROCm',
  'Datacenter',
];

interface GpuCalculatorBarProps {
  gpuPresets: GpuSpecV2[];
  selectedGpu: GpuSpecV2;
  onSelectGpuId: (gpuId: string) => void;
  customVramGb: number | null;
  onChangeCustomVramGb: (vramGb: number | null) => void;
  selectedCtx: number;
  onChangeCtx: (ctx: number) => void;
  kvQuant: KvQuantMode;
  onChangeKvQuant: (kv: KvQuantMode) => void;
  appleWiredBoost88: boolean;
  onToggleAppleWiredBoost88: (enabled: boolean) => void;
  hideIncompatible: boolean;
  onToggleHideIncompatible: (hide: boolean) => void;
  evaluatedModels: EvaluatedModelV2[];
}

export function GpuCalculatorBar({
  gpuPresets,
  selectedGpu,
  onSelectGpuId,
  customVramGb,
  onChangeCustomVramGb,
  selectedCtx,
  onChangeCtx,
  kvQuant,
  onChangeKvQuant,
  appleWiredBoost88,
  onToggleAppleWiredBoost88,
  hideIncompatible,
  onToggleHideIncompatible,
  evaluatedModels,
}: GpuCalculatorBarProps) {
  const { t, fmt, gpuGroupLabel } = useI18n();
  const [copiedSysctl, setCopiedSysctl] = useState(false);

  const groupedPresets = groupGpuPresets(gpuPresets);
  const isAppleMetal =
    selectedGpu.vendor === 'apple' || selectedGpu.backend === 'metal';
  const effectiveTotalVramGb = customVramGb ?? selectedGpu.vram_gb;
  const usableVramGb = computeUsableVramGb(
    selectedGpu,
    appleWiredBoost88,
    customVramGb
  );
  const effectiveFactor =
    isAppleMetal && appleWiredBoost88
      ? APPLE_BOOSTED_WIRED_FACTOR
      : selectedGpu.usable_vram_factor;

  const sysctlCommand = formatAppleSysctlCommand(selectedGpu, customVramGb);

  let nativeCount = 0;
  let q8Count = 0;
  let moeCount = 0;
  let exceedsCount = 0;
  for (const item of evaluatedModels) {
    if (item.model.modality === 'dit_hybrid') continue;
    if (item.fitTier === 'fit_native') nativeCount += 1;
    else if (item.fitTier === 'fit_q8_kv') q8Count += 1;
    else if (item.fitTier === 'fit_moe_offload') moeCount += 1;
    else exceedsCount += 1;
  }

  const handleCopySysctl = async () => {
    try {
      await navigator.clipboard.writeText(sysctlCommand);
      setCopiedSysctl(true);
      window.setTimeout(() => setCopiedSysctl(false), 2000);
    } catch {
      // Ignore clipboard failures in restricted test runners
    }
  };

  return (
    <section
      aria-label={t.gpuSectionAria}
      className="sticky top-0 z-30 border-b border-strong surface-1/95 backdrop-blur-md"
    >
      <div className="mx-auto max-w-[1440px] space-y-3 px-4 py-3 sm:px-6">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-12 md:items-end">
          {/* GPU Preset Selector */}
          <div className="min-w-0 md:col-span-4">
            <label
              htmlFor="gpu-preset-select"
              className="mb-1 flex flex-wrap items-center justify-between gap-1 text-xs font-semibold ink-secondary"
            >
              <span className="inline-flex items-center gap-1.5">
                <Cpu
                  className="h-3.5 w-3.5 shrink-0 text-[#56B4E9]"
                  aria-hidden="true"
                />
                <span>{t.gpuPresetLabel}</span>
              </span>
              <span className="font-mono text-xs ink-muted tabular-nums">
                {selectedGpu.mem_bw_gbps.toFixed(0)} GB/s{' '}
                {selectedGpu.backend.toUpperCase()}
              </span>
            </label>
            <select
              id="gpu-preset-select"
              value={selectedGpu.id}
              onChange={(e) => {
                onChangeCustomVramGb(null);
                onSelectGpuId(e.target.value);
              }}
              className="w-full rounded-lg border border-hairline surface-2 px-3 py-2 text-xs font-semibold ink-primary sm:text-sm"
            >
              {GROUP_ORDER.map((groupName) => {
                const items = groupedPresets[groupName];
                if (!items || items.length === 0) return null;
                return (
                  <optgroup
                    key={groupName}
                    label={gpuGroupLabel(groupName)}
                  >
                    {items.map((gpu) => (
                      <option key={gpu.id} value={gpu.id}>
                        {gpu.name} ({gpu.vram_gb} GB &middot;{' '}
                        {fmt(t.gpuOptionUsable, {
                          pct: Math.round(gpu.usable_vram_factor * 100),
                        })}
                        )
                      </option>
                    ))}
                  </optgroup>
                );
              })}
            </select>
          </div>

          {/* Custom VRAM Slider & Usable Ceiling Readout */}
          <div className="min-w-0 md:col-span-3">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-1 text-xs">
              <label
                htmlFor="custom-vram-slider"
                className="inline-flex items-center gap-1 font-semibold ink-secondary"
              >
                <HardDrive className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{t.vramCeilingLabel}</span>
              </label>
              <div className="flex items-center gap-1.5 font-mono tabular-nums">
                <span className="font-bold ink-primary">
                  {usableVramGb.toFixed(1)} GB
                </span>
                <span className="ink-muted">
                  / {effectiveTotalVramGb} GB ({Math.round(effectiveFactor * 100)}%)
                </span>
                {customVramGb !== null && (
                  <button
                    type="button"
                    onClick={() => onChangeCustomVramGb(null)}
                    className="tactile-btn inline-flex items-center rounded border border-hairline surface-2 px-1 py-0.5 text-[11px] ink-secondary hover:ink-primary"
                    aria-label={t.vramResetAria}
                    title={t.vramResetTitle}
                  >
                    <RotateCcw className="h-3 w-3" aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
            <input
              id="custom-vram-slider"
              type="range"
              min={4}
              max={192}
              step={1}
              value={effectiveTotalVramGb}
              onChange={(e) => {
                const next = Number(e.target.value);
                onChangeCustomVramGb(
                  next === selectedGpu.vram_gb ? null : next
                );
              }}
              aria-label={fmt(t.vramSliderAria, {
                total: effectiveTotalVramGb,
                usable: usableVramGb.toFixed(1),
              })}
              className="h-2 w-full cursor-pointer accent-[#56B4E9]"
            />
          </div>

          {/* Context Window Selector */}
          <div className="min-w-0 md:col-span-3">
            <span
              id="context-window-label"
              className="mb-1 block truncate text-xs font-semibold ink-secondary"
            >
              {t.contextWindowLabel} (<code className="font-mono">num_ctx</code>)
            </span>
            <div
              role="group"
              aria-labelledby="context-window-label"
              className="grid grid-cols-6 gap-1 rounded-lg border border-hairline surface-2 p-1"
            >
              {CONTEXT_OPTIONS.map((opt) => {
                const active = selectedCtx === opt.tokens;
                return (
                  <button
                    key={opt.tokens}
                    type="button"
                    aria-pressed={active}
                    onClick={() => onChangeCtx(opt.tokens)}
                    className={`tactile-btn rounded-md py-1 text-center font-mono text-xs font-semibold tabular-nums ${
                      active
                        ? 'bg-[#0072B2] text-white'
                        : 'ink-secondary hover:surface-3 hover:ink-primary'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* KV-Cache Quantization Toggle */}
          <div className="min-w-0 md:col-span-2">
            <span
              id="kv-quant-label"
              className="mb-1 block truncate text-xs font-semibold ink-secondary"
            >
              {t.kvPrecisionLabel}
            </span>
            <div
              role="group"
              aria-labelledby="kv-quant-label"
              className="grid grid-cols-2 gap-1 rounded-lg border border-hairline surface-2 p-1"
            >
              <button
                type="button"
                aria-pressed={kvQuant === 'fp16'}
                onClick={() => onChangeKvQuant('fp16')}
                className={`tactile-btn rounded-md py-1 text-center font-mono text-xs font-semibold ${
                  kvQuant === 'fp16'
                    ? 'bg-[#0072B2] text-white'
                    : 'ink-secondary hover:surface-3 hover:ink-primary'
                }`}
              >
                FP16
              </button>
              <button
                type="button"
                aria-pressed={kvQuant === 'q8_0'}
                onClick={() => onChangeKvQuant('q8_0')}
                className={`tactile-btn rounded-md py-1 text-center font-mono text-xs font-semibold ${
                  kvQuant === 'q8_0'
                    ? 'bg-[#009E73] text-white'
                    : 'ink-secondary hover:surface-3 hover:ink-primary'
                }`}
                title={t.kvQ8Title}
              >
                Q8_0 (0.55&times;)
              </button>
            </div>
          </div>
        </div>

        {/* Secondary Status Strip: Fit Counts + Hide Incompatible + Apple Metal sysctl helper */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-xs">
          <div
            aria-label={t.fitBreakdownAria}
            className="flex flex-wrap items-center gap-1.5 tabular-nums"
          >
            <span className="badge-fit-native inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-semibold">
              <span>{nativeCount}</span>
              <span>{t.fitNativeFull}</span>
            </span>
            <span className="badge-fit-q8 inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-semibold">
              <span>{q8Count}</span>
              <span>{t.fitQ8Full}</span>
            </span>
            <span className="badge-fit-moe inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-semibold">
              <span>{moeCount}</span>
              <span>{t.fitMoeFull}</span>
            </span>
            <span className="badge-fit-exceeds inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-semibold">
              <span>{exceedsCount}</span>
              <span>{t.fitExceedsFull}</span>
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {isAppleMetal && (
              <div className="flex flex-wrap items-center gap-2 rounded-lg border border-hairline surface-2 px-2.5 py-1">
                <label className="inline-flex cursor-pointer items-center gap-1.5 font-semibold ink-primary">
                  <input
                    type="checkbox"
                    checked={appleWiredBoost88}
                    onChange={(e) =>
                      onToggleAppleWiredBoost88(e.target.checked)
                    }
                    className="h-3.5 w-3.5 rounded accent-[#009E73]"
                  />
                  <span>{t.appleSysctlToggle}</span>
                </label>
                <code className="inline-flex items-center gap-1 rounded surface-1 px-2 py-0.5 font-mono text-[11px] ink-secondary break-all">
                  <Terminal className="h-3 w-3 shrink-0" aria-hidden="true" />
                  <span>{sysctlCommand}</span>
                </code>
                <button
                  type="button"
                  onClick={handleCopySysctl}
                  className="tactile-btn inline-flex items-center gap-1 rounded border border-hairline surface-1 px-1.5 py-0.5 text-[11px] font-semibold ink-primary hover:surface-3"
                  aria-label={t.appleSysctlCopyAria}
                >
                  {copiedSysctl ? (
                    <>
                      <Check
                        className="h-3 w-3 text-[#009E73]"
                        aria-hidden="true"
                      />
                      <span>{t.commonCopied}</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" aria-hidden="true" />
                      <span>{t.commonCopy}</span>
                    </>
                  )}
                </button>
              </div>
            )}

            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-hairline surface-2 px-2.5 py-1 font-semibold ink-primary">
              <input
                type="checkbox"
                checked={hideIncompatible}
                onChange={(e) => onToggleHideIncompatible(e.target.checked)}
                className="h-3.5 w-3.5 rounded accent-[#56B4E9]"
              />
              <EyeOff className="h-3.5 w-3.5 ink-secondary" aria-hidden="true" />
              <span>{t.hideIncompatible}</span>
            </label>
          </div>
        </div>
      </div>
    </section>
  );
}
