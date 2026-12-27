import { beforeEach, describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { App } from '../App';
import { SAMPLE_CANONICAL_BUNDLE_V2 } from '../test/fixtures';
import {
  en,
  es,
  LOCALE_STORAGE_KEY,
  pt,
  ru,
  SUPPORTED_LOCALES,
  TRANSLATIONS,
} from '../i18n';
import {
  presetTitle,
  scenarioShort,
  scenarioTitle,
} from '../i18n/catalog';
import { detectInitialLocale, matchNavigatorLocale } from '../i18n/types';

function extractPlaceholders(str: string): string[] {
  const matches = str.match(/\{[a-zA-Z0-9_]+\}/g) ?? [];
  return [...new Set(matches)].sort();
}

describe('Zero-Dependency 4-Locale i18n Engine (EN | ES | PT | RU) & WCAG 3.1.1 / 3.1.2', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '/');
    window.localStorage.clear();
    document.documentElement.lang = 'en';
  });

  it('enforces 100% key parity, non-empty strings, placeholder parity, and zero flag emojis across en, es, pt, ru', () => {
    const baseKeys = Object.keys(en).sort();
    expect(baseKeys.length).toBeGreaterThan(150);

    const emojiRegex = /[\u{1F1E6}-\u{1F1FF}\u{1F300}-\u{1FAFF}]/u;

    for (const locale of SUPPORTED_LOCALES) {
      const dict = TRANSLATIONS[locale];
      expect(Object.keys(dict).sort()).toEqual(baseKeys);

      for (const key of baseKeys) {
        const val = dict[key as keyof typeof en];
        expect(typeof val).toBe('string');
        expect(val.trim().length, `${locale}.${key} must be non-empty`).toBeGreaterThan(0);
        expect(val, `${locale}.${key} must not contain emojis`).not.toMatch(emojiRegex);

        // Every {placeholder} token in English must also be preserved in ES, PT, RU
        expect(
          extractPlaceholders(val),
          `${locale}.${key} placeholder mismatch vs en.${key}`
        ).toEqual(extractPlaceholders(en[key as keyof typeof en]));
      }
    }

    // Confirm distinct localized dictionaries
    expect(es.navTaskRouter).toBe('Enrutador de tareas');
    expect(pt.navTaskRouter).toBe('Roteador de tarefas');
    expect(ru.navTaskRouter).toBe('Маршрутизатор задач');
  });

  it('localizes all 10 canonical D01..D10 scenarios and all 21 S01..S21 presets across ES, PT, and RU', () => {
    const canonicalScenarios = [
      'D01_SWE_CODE',
      'D02_SQL_DATA',
      'D03_BFCL_TOOLS',
      'D04_IFEVAL_STRICT',
      'D05_RULER_ONTOLOGY',
      'D06_SRE_K8S',
      'D07_SECOPS_RE',
      'D08_GPQA_MATH',
      'D09_VIDEO_SVG_916',
      'D10_COPY_RECIPES',
    ];

    for (const id of canonicalScenarios) {
      for (const loc of ['es', 'pt', 'ru'] as const) {
        const s = scenarioShort(id, '__FALLBACK__', loc);
        const title = scenarioTitle(id, '__FALLBACK__', loc);
        expect(s).not.toBe('__FALLBACK__');
        expect(title).not.toBe('__FALLBACK__');
      }
      expect(scenarioTitle(id, 'English Title', 'en')).toBe('English Title');
    }

    for (let i = 1; i <= 21; i += 1) {
      const id = `S${String(i).padStart(2, '0')}`;
      for (const loc of ['es', 'pt', 'ru'] as const) {
        const localized = presetTitle(id, '__FALLBACK__', loc);
        expect(localized, `Missing ${loc} preset ${id}`).not.toBe('__FALLBACK__');
      }
      expect(presetTitle(id, 'Canonical EN Preset', 'en')).toBe(
        'Canonical EN Preset'
      );
    }
  });

  it('resolves locale precedence (?lang= > localStorage > navigator.languages > en) and rejects invalid codes', () => {
    expect(matchNavigatorLocale(['pt-BR', 'en-US'])).toBe('pt');
    expect(matchNavigatorLocale(['es-419', 'en'])).toBe('es');
    expect(matchNavigatorLocale(['ru-RU'])).toBe('ru');
    expect(matchNavigatorLocale(['ja-JP', 'de-DE'])).toBe('en');

    window.localStorage.setItem(LOCALE_STORAGE_KEY, 'es');
    expect(detectInitialLocale('')).toBe('es');
    expect(detectInitialLocale('?lang=ru')).toBe('ru');
    expect(detectInitialLocale('?lang=invalid')).toBe('es');

    window.localStorage.clear();
    expect(detectInitialLocale('?lang=pt')).toBe('pt');
    expect(detectInitialLocale('?lang=xx')).toBe('en');
  });

  it('switches live UI across RU, PT, ES, EN via HeaderBar segmented pills and enforces WCAG 3.1.1 & 3.1.2', async () => {
    window.history.replaceState(null, '', '/?lang=en');
    render(<App initialBundle={SAMPLE_CANONICAL_BUNDLE_V2} />);

    expect(document.documentElement.lang).toBe('en');

    // Switch to Russian (RU)
    const ruBtn = screen.getByRole('button', { name: /Русский \(RU\)/i });
    fireEvent.click(ruBtn);

    expect(ruBtn).toHaveAttribute('aria-pressed', 'true');
    expect(document.documentElement.lang).toBe('ru');
    expect(document.title).toBe(ru.documentTitle);
    expect(window.location.search).toContain('lang=ru');
    expect(window.localStorage.getItem(LOCALE_STORAGE_KEY)).toBe('ru');

    expect(screen.getByText('Доступная VRAM')).toBeInTheDocument();
    expect(screen.getByText('Маршрутизатор задач')).toBeInTheDocument();
    expect(screen.getByText('Граница Парето')).toBeInTheDocument();
    expect(screen.getByText('Таблица лидеров и матрица')).toBeInTheDocument();

    // Immutable technical identifiers remain untouched in Russian
    expect(
      screen.getAllByText('Qwen3 14B Abliterated').length
    ).toBeGreaterThan(0);
    expect(screen.getByRole('button', { name: 'FP16' })).toBeInTheDocument();

    // WCAG 3.1.2 Language of Parts: open Config modal in RU and verify lang="en" on English dataset fields
    const ruConfigBtns = screen.getAllByRole('button', {
      name: /Конфиг в 1 клик/i,
    });
    fireEvent.click(ruConfigBtns[0]!);
    const dialog = await screen.findByRole('dialog', {}, { timeout: 8000 });
    const englishTaggedNodes = dialog.querySelectorAll('[lang="en"]');
    expect(englishTaggedNodes.length).toBeGreaterThan(0);
    fireEvent.keyDown(window, { key: 'Escape' });

    // Switch to Portuguese (PT)
    const ptBtn = screen.getByRole('button', { name: /Português \(PT\)/i });
    fireEvent.click(ptBtn);
    expect(document.documentElement.lang).toBe('pt');
    expect(window.location.search).toContain('lang=pt');
    expect(screen.getByText('VRAM utilizável')).toBeInTheDocument();
    expect(screen.getByText('Fronteira de Pareto')).toBeInTheDocument();
    expect(screen.getByText('Roteador de tarefas')).toBeInTheDocument();

    // Switch to Spanish (ES)
    const esBtn = screen.getByRole('button', { name: /Español \(ES\)/i });
    fireEvent.click(esBtn);
    expect(document.documentElement.lang).toBe('es');
    expect(window.location.search).toContain('lang=es');
    expect(screen.getByText('VRAM utilizable')).toBeInTheDocument();
    expect(screen.getByText('Frontera de Pareto')).toBeInTheDocument();
    expect(screen.getByText('Enrutador de tareas')).toBeInTheDocument();

    // Switch back to English (EN)
    const enBtn = screen.getByRole('button', { name: /English \(EN\)/i });
    fireEvent.click(enBtn);
    expect(document.documentElement.lang).toBe('en');
    expect(window.location.search).toContain('lang=en');
    expect(screen.getByText('VRAM Ceiling')).toBeInTheDocument();
  });
});
