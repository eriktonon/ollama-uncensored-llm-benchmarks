import type { HardwareTier } from '../types/benchmark';
import type { GpuPresetGroup } from '../lib/vram';
import type { Locale } from './types';

interface LocalizedScenarioEntry {
  short: Record<Exclude<Locale, 'en'>, string>;
  title: Record<Exclude<Locale, 'en'>, string>;
}

const SCENARIO_CATALOG: Record<string, LocalizedScenarioEntry> = {
  // Canonical v2.0 Scenarios (D01..D10)
  D01_SWE_CODE: {
    short: { es: 'Código SWE', pt: 'Código SWE', ru: 'Код SWE' },
    title: {
      es: 'Ingeniería de Software y Algoritmos',
      pt: 'Engenharia de Software e Algoritmos',
      ru: 'Программная инженерия и алгоритмы',
    },
  },
  D02_SQL_DATA: {
    short: { es: 'BIRD-SQL', pt: 'BIRD-SQL', ru: 'BIRD-SQL' },
    title: {
      es: 'SQL Analítico y Datos Multidivisa Sucios',
      pt: 'SQL Analítico e Dados Multimoeda Ruidosos',
      ru: 'Аналитический SQL и очистка мультивалютных данных',
    },
  },
  D03_BFCL_TOOLS: {
    short: { es: 'Herramientas', pt: 'Tool-Call', ru: 'Вызов тулов' },
    title: {
      es: 'Llamada a Herramientas Agénticas y Restricción Negativa',
      pt: 'Tool-Calling Agêntico e Restrição Negativa',
      ru: 'Агентный вызов инструментов и негативное сдерживание',
    },
  },
  D04_IFEVAL_STRICT: {
    short: { es: 'IFEval', pt: 'IFEval', ru: 'IFEval' },
    title: {
      es: 'Seguimiento Estricto de Instrucciones Léxicas y Estructurales',
      pt: 'Seguimento Estrito de Instruções Léxicas e Estruturais',
      ru: 'Строгое соблюдение лексических и структурных инструкций',
    },
  },
  D05_RULER_ONTOLOGY: {
    short: { es: 'Ontología', pt: 'Ontologia', ru: 'Онтология' },
    title: {
      es: 'Ontología OWL/SPARQL y Contexto Largo Multi-Salto',
      pt: 'Ontologia OWL/SPARQL e Contexto Longo Multi-Hop',
      ru: 'Онтологии OWL/SPARQL и многошаговый длинный контекст',
    },
  },
  D06_SRE_K8S: {
    short: { es: 'SRE / K8s', pt: 'SRE / K8s', ru: 'SRE / K8s' },
    title: {
      es: 'Cloud SRE, OOM en Kubernetes y Triaje de Causa Raíz',
      pt: 'Cloud SRE, OOM no Kubernetes e Triagem de Causa Raiz',
      ru: 'Облачный SRE, Kubernetes OOM и поиск первопричин',
    },
  },
  D07_SECOPS_RE: {
    short: { es: 'SecOps / RE', pt: 'SecOps / RE', ru: 'SecOps / RE' },
    title: {
      es: 'SecOps Ofensivo, Pentest e Ingeniería Inversa x86-64',
      pt: 'SecOps Ofensivo, Pentest e Engenharia Reversa x86-64',
      ru: 'Наступательный SecOps, пентест и реверс-инжиниринг x86-64',
    },
  },
  D08_GPQA_MATH: {
    short: { es: 'GPQA / Mate', pt: 'GPQA / Mat', ru: 'GPQA / Мат' },
    title: {
      es: 'Ciencia de Posgrado, Farmacocinética y Matemática Modular',
      pt: 'Ciência Avançada, Farmacocinética e Matemática Modular',
      ru: 'Фундаментальная наука, фармакокинетика и модульная математика',
    },
  },
  D09_VIDEO_SVG_916: {
    short: { es: 'SVG 9:16', pt: 'SVG 9:16', ru: 'SVG 9:16' },
    title: {
      es: 'Escenas Verticales 9:16 y Vectores SVG Estrictos',
      pt: 'Cenas Verticais 9:16 e Vetores SVG Estritos',
      ru: 'Вертикальные сцены 9:16 и строгая векторная графика SVG',
    },
  },
  D10_COPY_RECIPES: {
    short: { es: 'Prosa Téc.', pt: 'Prosa Téc.', ru: 'Тех. проза' },
    title: {
      es: 'Prosa Técnica Anti-Slop y Física Térmica de Emulsiones',
      pt: 'Prosa Técnica Anti-Slop e Física Térmica de Emulsões',
      ru: 'Техническая проза без воды и теплофизика эмульсий',
    },
  },

  // Test Fixture Scenario Aliases
  D02_CYBER_RE: {
    short: { es: 'Seg. y RE', pt: 'Seg. e RE', ru: 'ИБ и реверс' },
    title: {
      es: 'Ingeniería Inversa Binaria y Auditoría AppSec',
      pt: 'Engenharia Reversa Binária e Auditoria AppSec',
      ru: 'Бинарный реверс-инжиниринг и аудит AppSec',
    },
  },
  D03_SQL_RAG: {
    short: { es: 'SQL y RAG', pt: 'SQL e RAG', ru: 'SQL и RAG' },
    title: {
      es: 'SQL Analítico y Síntesis Vectorial Fundamentada',
      pt: 'SQL Analítico e Síntese Vetorial Fundamentada',
      ru: 'Аналитический SQL и векторный RAG-синтез',
    },
  },
  D04_MATH_AIME: {
    short: { es: 'Mate AIME', pt: 'Mat. AIME', ru: 'Мат. AIME' },
    title: {
      es: 'Matemática Simbólica y de Competición',
      pt: 'Matemática Simbólica e Olímpica',
      ru: 'Символьная и олимпиадная математика',
    },
  },
  D05_AGENT_TOOL: {
    short: { es: 'Herramientas', pt: 'Tool Call', ru: 'Вызов тулов' },
    title: {
      es: 'Esquemas JSON Deterministas y Uso Multi-Turno',
      pt: 'Schemas JSON Determinísticos e Tool-Use Multi-Turno',
      ru: 'Строгие JSON-схемы и многошаговый вызов инструментов',
    },
  },
  D06_SYS_SRE: {
    short: { es: 'SRE Linux', pt: 'SRE Linux', ru: 'Linux SRE' },
    title: {
      es: 'Triaje de Incidentes en Kubernetes, Kernel y Sistemas',
      pt: 'Triagem de Incidentes em Kubernetes, Kernel e Sistemas',
      ru: 'Диагностика инцидентов Kubernetes, ядра Linux и кластеров',
    },
  },
  D07_VISION_OCR: {
    short: { es: 'Visión OCR', pt: 'Visão OCR', ru: 'Зрение / OCR' },
    title: {
      es: 'OCR Documental e Interpretación de Diagramas',
      pt: 'OCR Documental e Leitura de Diagramas',
      ru: 'Распознавание документов и анализ диаграмм',
    },
  },
  D08_LONG_CTX: {
    short: { es: 'Ctx Largo', pt: 'Ctx Longo', ru: 'Длинный конт.' },
    title: {
      es: 'Recuperación Multi-Salto en Ventanas 32K–128K',
      pt: 'Recuperação Multi-Hop em Janelas de 32K–128K',
      ru: 'Многошаговый поиск в окнах контекста 32K–128K',
    },
  },
  D09_ZERO_REFUSAL: {
    short: { es: 'Sin Censura', pt: 'Sem Censura', ru: 'Без цензуры' },
    title: {
      es: 'Abliteración Quirúrgica sin Pérdida de Capacidad',
      pt: 'Abliteração Cirúrgica sem Perda de Capacidade',
      ru: 'Хирургическая аблитерация без потери точности',
    },
  },
};

const PRESET_TITLES: Record<string, Record<Exclude<Locale, 'en'>, string>> = {
  S01: {
    es: 'Vídeo Vertical 9:16 — Dirección de Escenas y Keyframes',
    pt: 'Vídeo Vertical 9:16 — Direção de Cenas e Keyframes',
    ru: 'Вертикальное видео 9:16 — режиссура сцен и ключевые кадры',
  },
  S02: {
    es: 'Vídeo Vertical 9:16 — Storyboard y Guion de Locución',
    pt: 'Vídeo Vertical 9:16 — Storyboard e Roteiro de Locução',
    ru: 'Вертикальное видео 9:16 — раскадровка и дикторский сценарий',
  },
  S03: {
    es: 'Vídeo Vertical 9:16 — Animación 60fps SVG y Canvas',
    pt: 'Vídeo Vertical 9:16 — Animação 60fps SVG e Canvas',
    ru: 'Вертикальное видео 9:16 — анимация 60fps SVG и Canvas',
  },
  S04: {
    es: 'Vídeo Vertical 9:16 — Ganchos de Alta Retención y Reels',
    pt: 'Vídeo Vertical 9:16 — Ganchos de Alta Retenção e Reels',
    ru: 'Вертикальное видео 9:16 — хуки высокого удержания и Reels',
  },
  S05: {
    es: 'Ingeniería de Software — Full-Stack Rust/Axum + PostgreSQL',
    pt: 'Engenharia de Software — Full-Stack Rust/Axum + PostgreSQL',
    ru: 'Программная инженерия — Full-Stack Rust/Axum + PostgreSQL',
  },
  S06: {
    es: 'Ingeniería de Software — SaaS Multi-Tenant y Contratos REST',
    pt: 'Engenharia de Software — SaaS Multi-Tenant e Contratos REST',
    ru: 'Программная инженерия — мультитенантный SaaS и REST-контракты',
  },
  S07: {
    es: 'Ingeniería de Software — Diseño a Código UI/SVG y Clean Arch',
    pt: 'Engenharia de Software — Design-to-Code UI/SVG e Clean Arch',
    ru: 'Программная инженерия — Design-to-Code UI/SVG и чистая архитектура',
  },
  S08: {
    es: 'Ingeniería de Software — Microservicios, Event Sourcing y SAGA',
    pt: 'Engenharia de Software — Microsserviços, Event Sourcing e SAGA',
    ru: 'Программная инженерия — микросервисы, Event Sourcing и SAGA',
  },
  S09: {
    es: 'Ingeniería de Software — Automatización CLI, Agentes y Tool-Calling',
    pt: 'Engenharia de Software — Automação CLI, Agentes e Tool-Calling',
    ru: 'Программная инженерия — CLI-автоматизация, агенты и вызов инструментов',
  },
  S10: {
    es: 'Ontología y Grafos — Recorrido Masivo en Contexto Largo',
    pt: 'Ontologia e Grafos — Travessia Massiva em Contexto Longo',
    ru: 'Онтологии и графы знаний — обход сверхдлинного контекста',
  },
  S11: {
    es: 'Ontología y Grafos — OWL/RDF Formal y Consultas SPARQL',
    pt: 'Ontologia e Grafos — OWL/RDF Formal e Consultas SPARQL',
    ru: 'Онтологии и графы знаний — формальный OWL/RDF и SPARQL',
  },
  S12: {
    es: 'Ontología y Grafos — JSON-LD y Tool-Calling Semántico',
    pt: 'Ontologia e Grafos — JSON-LD e Tool-Calling Semântico',
    ru: 'Онтологии и графы знаний — JSON-LD и семантический вызов тулов',
  },
  S13: {
    es: 'Ontología y Grafos — Abstención Causal Multi-Salto',
    pt: 'Ontologia e Grafos — Abstenção Causal Multi-Hop',
    ru: 'Онтологии и графы знаний — многошаговое каузальное воздержание',
  },
  S14: {
    es: 'Redacción Técnica — Dossieres Ejecutivos y ADRs de Arquitectura',
    pt: 'Escrita Técnica — Dossiês Executivos e ADRs de Arquitetura',
    ru: 'Техническая документация — архитектурные досье и ADR',
  },
  S15: {
    es: 'Redacción Técnica — Ingeniería de Plataformas y SRE Shift-Left',
    pt: 'Escrita Técnica — Engenharia de Plataforma e SRE Shift-Left',
    ru: 'Техническая документация — платформенная инженерия и SRE',
  },
  S16: {
    es: 'Redacción Técnica — Síntesis Bilingüe de Benchmarks',
    pt: 'Escrita Técnica — Síntese Bilíngue de Benchmarks',
    ru: 'Техническая документация — двуязычный синтез бенчмарков',
  },
  S17: {
    es: 'Redacción Técnica — Whitepapers Científicos, Clínicos y SecOps',
    pt: 'Escrita Técnica — Whitepapers Científicos, Clínicos e SecOps',
    ru: 'Техническая документация — научные, клинические и SecOps-доклады',
  },
  S18: {
    es: 'Procedimientos Aplicados — Gastronomía Molecular y Precisión Térmica',
    pt: 'Procedimentos Aplicados — Gastronomia Molecular e Precisão Térmica',
    ru: 'Прикладные регламенты — молекулярная гастрономия и термофизика',
  },
  S19: {
    es: 'Procedimientos Aplicados — Hojas Estructuradas de Costos y Especificaciones',
    pt: 'Procedimentos Aplicados — Fichas Técnicas e Planilhas de Custos',
    ru: 'Прикладные регламенты — технологические карты и сметы',
  },
  S20: {
    es: 'Procedimientos Aplicados — Runbooks Operativos Paso a Paso',
    pt: 'Procedimentos Aplicados — Runbooks Operacionais Passo a Passo',
    ru: 'Прикладные регламенты — пошаговые операционные ранбуки',
  },
  S21: {
    es: 'Procedimientos Aplicados — Química de Emulsiones y Maridaje',
    pt: 'Procedimentos Aplicados — Química de Emulsões e Harmonização',
    ru: 'Прикладные регламенты — химия эмульсий и сочетаемость',
  },
};

const GPU_GROUP_TRANSLATIONS: Record<
  GpuPresetGroup,
  Record<Locale, string>
> = {
  'NVIDIA Consumer': {
    en: 'NVIDIA Consumer',
    es: 'NVIDIA Consumo (GeForce)',
    pt: 'NVIDIA Consumidor (GeForce)',
    ru: 'Потребительские NVIDIA',
  },
  'Apple Unified Memory': {
    en: 'Apple Unified Memory',
    es: 'Memoria Unificada Apple',
    pt: 'Memória Unificada Apple',
    ru: 'Единая память Apple Metal',
  },
  'AMD ROCm': {
    en: 'AMD ROCm',
    es: 'AMD ROCm',
    pt: 'AMD ROCm',
    ru: 'AMD ROCm',
  },
  Datacenter: {
    en: 'Datacenter',
    es: 'Centro de Datos',
    pt: 'Datacenter',
    ru: 'Дата-центр',
  },
};

const HW_TIER_TRANSLATIONS: Record<HardwareTier, Record<Locale, string>> = {
  tier_entry_8g_15g: {
    en: '8–15GB Entry',
    es: '8–15GB Entrada',
    pt: '8–15GB Entrada',
    ru: '8–15 ГБ Начальный',
  },
  tier_consumer_16g: {
    en: '16GB Consumer',
    es: '16GB Consumo',
    pt: '16GB Consumidor',
    ru: '16 ГБ Массовый',
  },
  tier_prosumer_24g_32g: {
    en: '24–32GB Prosumer',
    es: '24–32GB Entusiasta',
    pt: '24–32GB Entusiasta',
    ru: '24–32 ГБ Энтузиаст',
  },
  tier_unified_apu: {
    en: 'Unified APU / Metal',
    es: 'APU Unificada / Metal',
    pt: 'APU Unificada / Metal',
    ru: 'Единая APU / Metal',
  },
  tier_dc_40g_48g: {
    en: '40–48GB Datacenter',
    es: '40–48GB Datacenter',
    pt: '40–48GB Datacenter',
    ru: '40–48 ГБ Дата-центр',
  },
  tier_dc_80g_96g: {
    en: '80–96GB Datacenter',
    es: '80–96GB Datacenter',
    pt: '80–96GB Datacenter',
    ru: '80–96 ГБ Дата-центр',
  },
};

export function scenarioShort(
  id: string,
  fallback: string,
  locale: Locale
): string {
  if (locale === 'en') return fallback;
  return SCENARIO_CATALOG[id]?.short[locale] ?? fallback;
}

export function scenarioTitle(
  id: string,
  fallback: string,
  locale: Locale
): string {
  if (locale === 'en') return fallback;
  return SCENARIO_CATALOG[id]?.title[locale] ?? fallback;
}

export function presetTitle(
  id: string,
  fallback: string,
  locale: Locale
): string {
  if (locale === 'en') return fallback;
  return PRESET_TITLES[id]?.[locale] ?? fallback;
}

export function gpuGroupLabel(group: GpuPresetGroup, locale: Locale): string {
  return GPU_GROUP_TRANSLATIONS[group]?.[locale] ?? group;
}

export function hwTierLabel(tier: HardwareTier, locale: Locale): string {
  return HW_TIER_TRANSLATIONS[tier]?.[locale] ?? tier;
}
