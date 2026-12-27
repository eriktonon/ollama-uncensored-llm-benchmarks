import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  type ReactNode,
} from 'react';
import { en } from './en';
import { es } from './es';
import { pt } from './pt';
import { ru } from './ru';
import {
  gpuGroupLabel,
  hwTierLabel,
  presetTitle,
  scenarioShort,
  scenarioTitle,
} from './catalog';
import {
  formatTemplate,
  LOCALE_OPTIONS,
  LOCALE_STORAGE_KEY,
  SUPPORTED_LOCALES,
  type Locale,
  type TranslationDictionary,
} from './types';
import type { GpuPresetGroup } from '../lib/vram';
import type { HardwareTier } from '../types/benchmark';

export const TRANSLATIONS: Record<Locale, TranslationDictionary> = {
  en,
  es,
  pt,
  ru,
};

export interface I18nContextValue {
  locale: Locale;
  setLocale: (next: Locale) => void;
  t: TranslationDictionary;
  fmt: (template: string, vars: Record<string, string | number>) => string;
  scenarioShort: (id: string, fallback: string) => string;
  scenarioTitle: (id: string, fallback: string) => string;
  presetTitle: (id: string, fallback: string) => string;
  gpuGroupLabel: (group: GpuPresetGroup) => string;
  hwTierLabel: (tier: HardwareTier) => string;
}

const DEFAULT_I18N_VALUE: I18nContextValue = {
  locale: 'en',
  setLocale: () => {},
  t: en,
  fmt: formatTemplate,
  scenarioShort: (id, fallback) => scenarioShort(id, fallback, 'en'),
  scenarioTitle: (id, fallback) => scenarioTitle(id, fallback, 'en'),
  presetTitle: (id, fallback) => presetTitle(id, fallback, 'en'),
  gpuGroupLabel: (group) => gpuGroupLabel(group, 'en'),
  hwTierLabel: (tier) => hwTierLabel(tier, 'en'),
};

const I18nContext = createContext<I18nContextValue>(DEFAULT_I18N_VALUE);

interface I18nProviderProps {
  locale: Locale;
  onChangeLocale: (next: Locale) => void;
  children: ReactNode;
}

export function I18nProvider({
  locale,
  onChangeLocale,
  children,
}: I18nProviderProps) {
  const t = TRANSLATIONS[locale] ?? en;

  const scShort = useCallback(
    (id: string, fallback: string) => scenarioShort(id, fallback, locale),
    [locale]
  );
  const scTitle = useCallback(
    (id: string, fallback: string) => scenarioTitle(id, fallback, locale),
    [locale]
  );
  const prTitle = useCallback(
    (id: string, fallback: string) => presetTitle(id, fallback, locale),
    [locale]
  );
  const grpLabel = useCallback(
    (group: GpuPresetGroup) => gpuGroupLabel(group, locale),
    [locale]
  );
  const tierLbl = useCallback(
    (tier: HardwareTier) => hwTierLabel(tier, locale),
    [locale]
  );

  const value = useMemo<I18nContextValue>(
    () => ({
      locale,
      setLocale: onChangeLocale,
      t,
      fmt: formatTemplate,
      scenarioShort: scShort,
      scenarioTitle: scTitle,
      presetTitle: prTitle,
      gpuGroupLabel: grpLabel,
      hwTierLabel: tierLbl,
    }),
    [locale, onChangeLocale, t, scShort, scTitle, prTitle, grpLabel, tierLbl]
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nContextValue {
  return useContext(I18nContext);
}

export {
  en,
  es,
  pt,
  ru,
  LOCALE_OPTIONS,
  LOCALE_STORAGE_KEY,
  SUPPORTED_LOCALES,
  type Locale,
  type TranslationDictionary,
};
