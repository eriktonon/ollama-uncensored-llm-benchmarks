import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Layers,
} from 'lucide-react';
import type { FitTier } from '../types/benchmark';

interface FitBadgeProps {
  fitTier: FitTier;
  compact?: boolean;
}

const FIT_BADGE_META: Record<
  FitTier,
  {
    label: string;
    shortLabel: string;
    className: string;
    Icon: typeof CheckCircle2;
  }
> = {
  fit_native: {
    label: '100% GPU Native',
    shortLabel: '100% GPU Native',
    className: 'badge-fit-native',
    Icon: CheckCircle2,
  },
  fit_q8_kv: {
    label: 'Fits with Q8_0 KV-Cache',
    shortLabel: 'Fits w/ Q8_0 KV',
    className: 'badge-fit-q8',
    Icon: Cpu,
  },
  fit_moe_offload: {
    label: 'MoE Partial RAM Offload',
    shortLabel: 'MoE RAM Offload',
    className: 'badge-fit-moe',
    Icon: Layers,
  },
  exceeds_vram: {
    label: 'Exceeds VRAM',
    shortLabel: 'Exceeds VRAM',
    className: 'badge-fit-exceeds',
    Icon: AlertTriangle,
  },
};

export function FitBadge({ fitTier, compact = false }: FitBadgeProps) {
  const meta = FIT_BADGE_META[fitTier];
  const Icon = meta.Icon;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-xs font-semibold leading-5 whitespace-nowrap ${meta.className}`}
      title={meta.label}
    >
      <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span>{compact ? meta.shortLabel : meta.label}</span>
    </span>
  );
}

export function getFitTierLabel(fitTier: FitTier): string {
  return FIT_BADGE_META[fitTier].label;
}
