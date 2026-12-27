import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Layers,
} from 'lucide-react';
import type { FitTier } from '../types/benchmark';
import { TRANSLATIONS, useI18n, type Locale } from '../i18n';

interface FitBadgeProps {
  fitTier: FitTier;
  compact?: boolean;
}

const FIT_BADGE_VISUAL: Record<
  FitTier,
  {
    className: string;
    Icon: typeof CheckCircle2;
  }
> = {
  fit_native: {
    className: 'badge-fit-native',
    Icon: CheckCircle2,
  },
  fit_q8_kv: {
    className: 'badge-fit-q8',
    Icon: Cpu,
  },
  fit_moe_offload: {
    className: 'badge-fit-moe',
    Icon: Layers,
  },
  exceeds_vram: {
    className: 'badge-fit-exceeds',
    Icon: AlertTriangle,
  },
};

export function getFitTierLabel(fitTier: FitTier, locale: Locale = 'en'): string {
  const dict = TRANSLATIONS[locale];
  switch (fitTier) {
    case 'fit_native':
      return dict.fitNativeFull;
    case 'fit_q8_kv':
      return dict.fitQ8Full;
    case 'fit_moe_offload':
      return dict.fitMoeFull;
    case 'exceeds_vram':
      return dict.fitExceedsFull;
  }
}

export function FitBadge({ fitTier, compact = false }: FitBadgeProps) {
  const { t } = useI18n();
  const visual = FIT_BADGE_VISUAL[fitTier];
  const Icon = visual.Icon;

  const fullLabel =
    fitTier === 'fit_native'
      ? t.fitNativeFull
      : fitTier === 'fit_q8_kv'
        ? t.fitQ8Full
        : fitTier === 'fit_moe_offload'
          ? t.fitMoeFull
          : t.fitExceedsFull;

  const shortLabel =
    fitTier === 'fit_native'
      ? t.fitNativeShort
      : fitTier === 'fit_q8_kv'
        ? t.fitQ8Short
        : fitTier === 'fit_moe_offload'
          ? t.fitMoeShort
          : t.fitExceedsShort;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-xs font-semibold leading-5 whitespace-nowrap ${visual.className}`}
      title={fullLabel}
    >
      <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span>{compact ? shortLabel : fullLabel}</span>
    </span>
  );
}
