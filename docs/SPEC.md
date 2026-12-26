# Technical Specification (SPEC) — `ollama-uncensored-llm-benchmarks` v2.0

## Why
The `ollama.com/eriktonon` open-weights model ecosystem has surpassed **129,000+ pulls across 40 Ollama Hub repositories** (spanning `2B` ternary `Q2_0` edge builds up to `196B-A11B` sparse MoE and `6` multimodal DiT image synthesis pipelines). However, static 109 KB Markdown tables and 300-DPI raster PNG posters break mobile readability, fail WCAG 2.1 AA colorblindness accessibility, conflate PCIe CPU-offload speeds (`1.5 tok/s` on 15GB T4) with full-VRAM datacenter speeds (`330.6 tok/s` on 80GB H100), and leave developers without drop-in agent configs or a reproducible tool to submit their own consumer GPU benchmarks.

## Capabilities
- **Compile Canonical Normalized Telemetry (`v2.0`)**: Aggregate all 52 tested Ollama images (46 LLM/VLM + 6 DiT), 10 deterministic `RouterBench` execution domains (`D01..D10`), 21 task routing presets (`S01..S21`), and multimodal side-by-side renders into a single schema-validated `data/dist/benchmarks.canonical.v2.json` (`< 45 KB` Brotli), eliminating duplicated count-named snapshots.
- **Quarantine Hardware Residency Modes**: Separate intrinsic model quality (`Precision %`, `Hallucination %`, `Zero-Refusal Gate`) from hardware execution runs (`hw_tier` + `residency_mode`), isolating `partial_cpu_offload` PCIe-bottlenecked runs from `full_vram` speed rankings.
- **Render Dual-Theme Camo-Safe Vector Charts**: Deterministically generate dark/light `<picture>` SVGs using Okabe-Ito and OKLCH Cividis colorblind-safe scales (`>= 4.5:1` WCAG 2.1 AA contrast) for instant mobile/desktop GitHub `README.md` scanning (`< 38 KB` Markdown, `-95%` above-the-fold image payload).
- **Serve Zero-Backend Interactive GPU & Task Observatory**: Provide a static GitHub Pages Web App (`<= 120 KB` Brotli initial transfer) featuring a dynamic VRAM + KV-Cache + Apple Unified Memory (`0.75x` Metal wired limit) calculator, multi-domain Task Router (`D01..D10`), Pareto frontier scatter plot, 2-to-4 model diff drawer, 1-click config copy (`ollama run`, Continue.dev, OpenWebUI, cURL), and a `1024x1024` Multimodal A/B Lightbox with `2.5x` synchronized loupe.
- **Deliver Drop-In Local Agent Toolkits & Foundry Recipes**: Ship ready-to-import configs for RooCode, Cline, Continue.dev, LiteLLM, and OpenWebUI (`/toolkits/`), alongside the open-source in-place GGUF v3 header patcher (`THINK_LEN=0`), 40 canonical `Modelfiles`, and an honest failure-modes audit (`/recipes/` & `/leaderboards/`).
- **Enable Verified Crowd-Sourced Consumer GPU Benchmarks**: Provide a pure-Rust zero-OpenSSL CLI (`crates/ollama-bench`) and an automated 5-gate GitHub Actions CI intake (`registry.ollama.ai` SHA-256 digest match, `/api/ps` residency check, Roofline `1.15x` bandwidth ceiling, OPSEC sanitizer, and content-addressed inbox `data/runs/community/<sha256_12>.json`).

## Constraints
- **Zero-Backend Public Hosting**: 100% static asset deployment on GitHub Pages CDN with strict Content-Security-Policy (`default-src 'self'`).
- **Pure-Rust Automation**: All data compilation, SVG generation, GGUF header patching CLI, and CI benchmark verification implemented in native Rust (`crates/ollama-bench`) with zero OpenSSL/C runtime dependencies.
- **Accessibility & Design Craft**: Strict WCAG 2.1 AA compliance, Okabe-Ito / OKLCH Cividis palettes, `tabular-nums` typography, and zero AI-Slop copy or decorative gradients.
- **Strict Public OPSEC & Zero-PII**: Zero private RFC1918 addresses, local hostnames, `$USER` paths, or internal workspace identifiers anywhere in schemas, code, commits, or community submissions.
- **Open-Source Licensing**: Repository code, schemas, toolkits, and benchmark datasets licensed under `Apache-2.0` (`LICENSE` + `CITATION.cff`).

## Non-goals
- Bundling heavy browser WebAssembly analytical engines (`DuckDB-Wasm` `~9.6 MB` or `SQLite-Wasm`) while dataset rows remain below `50,000`.
- Operating a stateful backend API, database server, or user authentication system for community benchmark submissions.
- Re-quantizing multi-gigabyte model weights inside CI workflows (GGUF `THINK_LEN=0` recipes operate solely on GGUF v3 metadata headers).

## Success signal
- `ollama-bench compile` validates all 52 catalog models, 39x10 `RouterBench` scores, and 6 DiT suites against `benchmark.schema.v2.json` in `< 100 ms` with zero duplicated `master_benchmark_*` files.
- `README.md` size drops from `109 KB` to `< 38 KB` and above-the-fold visual payload drops from `6.31 MB` to `< 320 KB` across 4 dual-theme SVG pairs, scoring `<= 15/100` on deterministic Anti-Slop audit.
- `web/` builds cleanly under TypeScript strict mode with initial JS+CSS+Data Brotli payload `<= 120 KB` and passes all unit tests (VRAM/KV calculator, Task Router, Pareto frontier, URL state).
- All 5 CI verification gates (`cargo test` in `crates/ollama-bench`) deterministically reject forged digests, Roofline physics violations, PCIe offload masquerading, and RFC1918/PII leaks.
