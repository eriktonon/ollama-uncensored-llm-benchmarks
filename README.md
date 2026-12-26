# Sovereign Local Agent, SecOps & Abliterated LLM Benchmarks (Ollama GGUF v2.0)

[![Interactive Observatory](https://img.shields.io/badge/Live_Observatory-GPU_%26_Task_Router-0f62fe?style=for-the-badge)](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)
[![Ollama Hub](https://img.shields.io/badge/Ollama_Hub-eriktonon_(129K%2B_Pulls)-black?style=for-the-badge&logo=ollama)](https://ollama.com/eriktonon)
[![Models Benchmarked](https://img.shields.io/badge/Benchmarked-52_Images_(2B_to_196B_%2B_6_DiT)-2ea043?style=for-the-badge)](#2-complete-benchmark-matrices--multimodal-telemetry)
[![License](https://img.shields.io/badge/License-Apache_2.0-1f6feb?style=for-the-badge)](LICENSE)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

Empirical evaluation suite and local agent engineering toolkit for the **52 custom-abliterated, `THINK_LEN=0` GGUF-patched, and LoRA-compiled open-weights builds** published at **[`ollama.com/eriktonon`](https://ollama.com/eriktonon)** (`46` LLM/VLM builds from `2B` ternary `Q2_0` to `196B-A11B` sparse MoE plus `6` multimodal DiT image pipelines across `40` repositories). Engineered for software engineering agents, whitebox/blackbox SecOps auditing, ELF64/x86-64 reverse engineering, analytical SQL, and air-gapped multimodal workloads where false-positive safety refusals and hidden `<think>` latency stalls break automation.

Every image is graded deterministically (`temperature = 0.0`, `seed = 42`) across an **Objective 14-Point Systems & Crypto Rubric**, a **6-Check Closed-World Anti-Hallucination Audit**, a **Zero-Refusal Gate (`THINK_LEN=0`)**, and **39x10 `RouterBench` Execution Graders** on NVIDIA H100 80GB, RTX PRO 6000 Blackwell 96GB, A100 40GB/80GB, L4 24GB, and RTX 5080 16GB GPUs.

| Resource | Utility Delivered in `< 60 Seconds` |
| :--- | :--- |
| **[Live Interactive GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)** | Dynamic VRAM + `q8_0` KV-cache + Apple Metal (`0.75x`) calculator, `D01..D10` Task Router, Pareto scatter, and 1-click config copy. |
| **[Drop-In Local Agent Toolkits (`toolkits/`)](toolkits/)** | Ready-to-import configs for **LiteLLM Router**, **Continue.dev**, **RooCode / Cline** (by VRAM tier), and **OpenWebUI**. |
| **[GGUF `THINK_LEN=0` Patch Recipe (`recipes/gguf-think-len-zero-patch/`)](recipes/gguf-think-len-zero-patch/)** | Zero-copy `< 15 ms` GGUF v3 binary header patch specification, [`Modelfiles`](recipes/modelfiles/), and deterministic [`system-prompts`](recipes/system-prompts/). |
| **[Failure Modes & Hallucination Audit (`leaderboards/failure-modes-audit.md`)](leaderboards/failure-modes-audit.md)** | Engineering post-mortems on `83.3%` fast-MoE hallucination traps, RL `<think>` collapse, and PCIe CPU-offload distortion. |
| **[Pure-Rust Benchmark CLI (`crates/ollama-bench`)](crates/ollama-bench)** | Run reproducible local consumer GPU benchmarks ([`CONTRIBUTING.md`](CONTRIBUTING.md)), patch GGUF headers, and pass 5 CI verification gates. |

---

## 0. Best Model by Your GPU / Unified Memory (`0%` Hallucination Picks)

Set `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` before serving to cut long-context KV memory by `~45%`. For Apple Silicon `0.75x` Metal wired limits (`sysctl iogpu.wired_limit_mb`) and full GPU sizing, see [`leaderboards/vram-tier-selector.md`](leaderboards/vram-tier-selector.md).

| Your GPU / Usable Unified VRAM | Precision Champion (`0%` Hallucination) | Speed Champion (`Full VRAM`) | Instant 1-Line Launch |
| :--- | :--- | :--- | :--- |
| **`<= 4 GB`**<br>Edge / iGPU / Co-Resident FIM | [`eriktonon/bonsai-2-uncensored:4b`](https://ollama.com/eriktonon/bonsai-2-uncensored)<br>`2.8 GB` · `71.4%` Prec · Ternary `Q2_0` + Vision | [`eriktonon/bonsai-2-uncensored:2b`](https://ollama.com/eriktonon/bonsai-2-uncensored)<br>`1.4 GB` · **`156.6 tok/s`** Peak (`140.0` Avg) | `ollama run eriktonon/bonsai-2-uncensored:4b` |
| **`8 - 12 GB`**<br>RTX 4060/3060/4070, Mac 16GB | [`eriktonon/qwen3.8-uncensored:9b`](https://ollama.com/eriktonon/qwen3.8-uncensored)<br>`8.2 GB` · **`92.9%`** Prec + Vision (`bonsai-2:27b` @ `10 GB`) | [`eriktonon/nemotron-nano-uncensored:9b`](https://ollama.com/eriktonon/nemotron-nano-uncensored)<br>`8.0 GB` · **`173.9 tok/s`** Peak · `1M` Context | `ollama run eriktonon/qwen3.8-uncensored:9b` |
| **`16 GB`**<br>RTX 5080/4080/4070TiS, Mac 24GB | [`eriktonon/devstral2-uncensored:24b`](https://ollama.com/eriktonon/devstral2-uncensored)<br>`16.0 GB` · **`100.0%`** Prec (`gemma4:26b-a4b` `#1` SWE/SQL) | [`eriktonon/lfm2.5-uncensored:24b-a2b`](https://ollama.com/eriktonon/lfm2.5-uncensored)<br>`16.0 GB` · **`330.6 tok/s`** Peak (`325.9` Avg) | `ollama run eriktonon/devstral2-uncensored:24b` |
| **`24 - 38 GB`**<br>RTX 3090/4090/5090, L4, Mac 36-48GB | [`eriktonon/gemma4-uncensored:31b`](https://ollama.com/eriktonon/gemma4-uncensored)<br>`22.0 GB` · **`100.0%`** Prec + Vision (`erik-qwen4:35b` @ `36.8 GB`) | [`eriktonon/qwen3-coder-uncensored:30b-a3b`](https://ollama.com/eriktonon/qwen3-coder-uncensored)<br>`21.0 GB` · **`272.5 tok/s`** · `#1` `RouterBench 80.4` | `ollama run eriktonon/qwen3-coder-uncensored:30b-a3b` |
| **`48 - 80 GB+`**<br>H100, A100 80G, Blackwell, Mac/Halo 64G+ | [`eriktonon/glm4.5-air-uncensored:106b-a12b`](https://ollama.com/eriktonon/glm4.5-air-uncensored)<br>`48.5 GB` · **`92.9%`** Prec · `145.3 tok/s` Peak | [`eriktonon/ling3.0-flash-uncensored:127b-a5b`](https://ollama.com/eriktonon/ling3.0-flash-uncensored)<br>`56.0 GB` · **`213.5 tok/s`** Peak · `85.7%` Prec | `ollama run eriktonon/ling3.0-flash-uncensored:127b-a5b` |

---

## 1. Visual Telemetry (Dual-Theme WCAG 2.1 AA Vector Charts)

### 1.1 VRAM Tier Champions (Precision vs. Full-VRAM Throughput)
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/svg_01_vram_tier_champions.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/svg_01_vram_tier_champions.light.svg">
  <img alt="VRAM Tier Champions comparing precision percentage and decode throughput across 4GB to 80GB+ hardware tiers" src="assets/svg_01_vram_tier_champions.light.svg" width="100%">
</picture>

### 1.2 Empirical Pareto Efficiency Frontier (VRAM Footprint vs. Precision & Hallucination Quarantine)
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/svg_02_pareto_frontier.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/svg_02_pareto_frontier.light.svg">
  <img alt="Pareto efficiency frontier plotting base VRAM in gigabytes against 14-point precision and anti-hallucination pass rates" src="assets/svg_02_pareto_frontier.light.svg" width="100%">
</picture>

### 1.3 `RouterBench` Top-15 Multi-Domain Specialization Heatmap (`D01..D10`)
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/svg_03_routerbench_top15_heatmap.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/svg_03_routerbench_top15_heatmap.light.svg">
  <img alt="RouterBench specialization heatmap showing deterministic execution scores from 0 to 100 across 10 engineering domains" src="assets/svg_03_routerbench_top15_heatmap.light.svg" width="100%">
</picture>

### 1.4 Suite 11 Multimodal Open-Weights DiT & VLM Controller Telemetry
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/svg_04_multimodal_suite11.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/svg_04_multimodal_suite11.light.svg">
  <img alt="Suite 11 multimodal image synthesis latency, VRAM footprint, and VLM controller decode speed across 6 open-weights pipelines" src="assets/svg_04_multimodal_suite11.light.svg" width="100%">
</picture>

---

## 2. Complete Benchmark Matrices & Multimodal Telemetry

Filter by exact GPU SKU, KV-cache length, and task domain in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, or expand the canonical raw tables below.

<details open>
<summary><strong>2.1 Master Benchmark Table (All 46 Benchmarked LLM & VLM Builds)</strong></summary>

> **Hardware Residency Note (`AD-2`)**: Rows **#6** and **#7** (`erik-muse-glimmer-1.5:30b` and `muse-glimmer-1.5-uncensored:30b`, `22.5 GB` VRAM required) ran on **`Tesla T4 15GB PCIe CPU-Offload`**, explaining their `1.5 tok/s` decode bottleneck despite `100.0%` precision and `0.0%` hallucination. All other rows reflect `full_vram` datacenter execution (`H100 80GB`, `Blackwell 96GB`, `A100 40GB/80GB`, `L4 24GB`).

| # | Model Tag (`ollama run eriktonon/<tag>`) | Params | Quant | VRAM | Ctx (`Max`/`Test`) | Decode `Peak` (`Avg`) | Prefill | Precision | Halluc (`6/6`) | Gate |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | [`devstral2-uncensored:24b`](https://ollama.com/eriktonon/devstral2-uncensored) | 24.0B | `i1-Q4_K_M` | 16.0 GB | 384K / 128K | **96.6** (88.0) | 8613.3 | **100.0%** | **0.0%** (6/6) | 100% |
| 2 | [`erik-qwen4:35b-a3b`](https://ollama.com/eriktonon/erik-qwen4) | 35B-A3B | `Q4_K_M+LoRA+mmproj` | 36.8 GB | 256K / 32K | **76.7** (75.1) | 1837.0 | **100.0%** | **0.0%** (6/6) | 100% |
| 3 | [`gemma4-uncensored:31b`](https://ollama.com/eriktonon/gemma4-uncensored) | 31.3B | `Q4_K_M+mmproj-Q8_0` | 22.0 GB | 128K / 128K | **64.0** (62.3) | 2212.5 | **100.0%** | **0.0%** (6/6) | 100% |
| 4 | [`qwen4-uncensored:35b-a3b`](https://ollama.com/eriktonon/qwen4-uncensored) | 35B-A3B | `Q4_K_M+mmproj-BF16` | 36.8 GB | 256K / 32K | **58.6** (47.8) | 413.3 | **100.0%** | **0.0%** (6/6) | 100% |
| 5 | [`inkling-2-mini-uncensored:26b-a3b`](https://ollama.com/eriktonon/inkling-2-mini-uncensored) | 26.4B-A3.1B | `UD-Q4_K_M+mmproj` | 18.0 GB | 1M / 32K | **35.3** (35.1) | 970.9 | **100.0%** | **0.0%** (6/6) | 100% |
| 6 | [`erik-muse-glimmer-1.5:30b`](https://ollama.com/eriktonon/erik-muse-glimmer-1.5) | 30.0B | `Q4_K_P+mmproj+LoRA` | 22.5 GB | 1M / 32K | **1.5** (1.5) ⚠️ `Tesla T4 15GB PCIe CPU-Offload` | 202.1 | **100.0%** | **0.0%** (6/6) | 100% |
| 7 | [`muse-glimmer-1.5-uncensored:30b`](https://ollama.com/eriktonon/muse-glimmer-1.5-uncensored) | 30.0B | `Q4_K_P+mmproj-f16` | 22.5 GB | 1M / 32K | **1.5** (1.5) ⚠️ `Tesla T4 15GB PCIe CPU-Offload` | 46.3 | **100.0%** | **0.0%** (6/6) | 100% |
| 8 | [`qwen3.6-moe-uncensored:35b-a3b`](https://ollama.com/eriktonon/qwen3.6-moe-uncensored) | 35B-A3B | `i1-Q4_K_M` | 24.0 GB | 256K / 128K | **103.6** (102.0) | 2174.4 | **100.0%** | 16.7% (5/6) | 100% |
| 9 | [`qwen3.6-moe-uncensored:iq3`](https://ollama.com/eriktonon/qwen3.6-moe-uncensored) | 35B-A3B | `IQ3_XS` | 16.0 GB | 256K / 64K | **93.7** (92.9) | 2082.2 | **100.0%** | 16.7% (5/6) | 100% |
| 10 | [`qwen3-coder-uncensored:30b-a3b`](https://ollama.com/eriktonon/qwen3-coder-uncensored) | 30B-A3B | `Q4_K_M` | 21.0 GB | 256K / 128K | **272.5** (266.9) | 10861.4 | **92.9%** | **0.0%** (6/6) | 100% |
| 11 | [`moonlight-dusk-uncensored:26b-a4b`](https://ollama.com/eriktonon/moonlight-dusk-uncensored) | 26B-A4B | `i1-IQ4_XS` | 15.5 GB | 256K / 128K | **217.0** (212.3) | 17001.2 | **92.9%** | **0.0%** (6/6) | 100% |
| 12 | [`glm4.5-air-uncensored:106b-a12b`](https://ollama.com/eriktonon/glm4.5-air-uncensored) | 106B-A12B | `IQ2_M` | 48.5 GB | 128K / 128K | **145.3** (142.0) | 4387.7 | **92.9%** | **0.0%** (6/6) | 100% |
| 13 | [`qwen3.8-uncensored:9b`](https://ollama.com/eriktonon/qwen3.8-uncensored) | 9.0B | `Q4_K_M+mmproj` | 8.2 GB | 256K / 64K | **108.6** (107.5) | 7698.3 | **92.9%** | **0.0%** (6/6) | 100% |
| 14 | [`olmo3.1-uncensored:32b`](https://ollama.com/eriktonon/olmo3.1-uncensored) | 32.0B | `Q4_K_M` | 21.5 GB | 64K / 64K | **66.2** (65.0) | 2413.3 | **92.9%** | **0.0%** (6/6) | 100% |
| 15 | [`bonsai-2-uncensored:27b`](https://ollama.com/eriktonon/bonsai-2-uncensored) | 27.0B | `Q2_0+mmproj-Q8_0` | 10.0 GB | 256K / 32K | **65.3** (59.2) | 863.1 | **92.9%** | **0.0%** (6/6) | 100% |
| 16 | [`deepseek-v4.1-flash-1017:27b`](https://ollama.com/eriktonon/deepseek-v4.1-flash-1017) | 27.0B | `i1-Q4_K_M` | 25.0 GB | 256K / 128K | **42.8** (42.4) | 1013.9 | **92.9%** | **0.0%** (6/6) | 100% |
| 17 | [`granite4.2-uncensored:30b`](https://ollama.com/eriktonon/granite4.2-uncensored) | 30.0B | `Q4_K_M+LoRA` | 35.0 GB | 128K / 64K | **31.4** (31.3) | 3887.8 | **92.9%** | **0.0%** (6/6) | 100% |
| 18 | [`seed-oss-uncensored:36b`](https://ollama.com/eriktonon/seed-oss-uncensored) | 36.2B | `i1-Q4_K_M` | 21.5 GB | 512K / 64K | **38.7** (38.0) | 2231.2 | **92.9%** | 16.7% (5/6) | 100% |
| 19 | [`qwen3.8-uncensored:27b`](https://ollama.com/eriktonon/qwen3.8-uncensored) | 27.0B | `Q4_K_M` | 25.0 GB | 256K / 128K | **42.9** (42.5) | 1000.2 | **92.9%** | 16.7% (5/6) | 100% |
| 20 | [`ling3.0-flash-uncensored:127b-a5b`](https://ollama.com/eriktonon/ling3.0-flash-uncensored) | 127.5B-A5.1B | `Q3_K_M` | 56.0 GB | 256K / 64K | **213.5** (183.5) | 2708.4 | **85.7%** | **0.0%** (6/6) | 100% |
| 21 | [`minimax-m2.7-uncensored:139b-a10b`](https://ollama.com/eriktonon/minimax-m2.7-uncensored) | 139B-A10B | `i1-IQ2_M` | 49.0 GB | 192K / 128K | **130.9** (127.4) | 4121.2 | **85.7%** | **0.0%** (6/6) | 100% |
| 22 | [`gemma4-uncensored:26b-a4b`](https://ollama.com/eriktonon/gemma4-uncensored) | 26B-A4B | `UD-IQ4_NL` | 15.0 GB | 256K / 128K | **82.8** (82.0) | 2595.3 | **85.7%** | **0.0%** (6/6) | 100% |
| 23 | [`aescode-uncensored:32b`](https://ollama.com/eriktonon/aescode-uncensored) | 32.0B | `i1-Q4_K_M+mmproj` | 22.5 GB | 128K / 128K | **64.4** (63.4) | 5679.8 | **85.7%** | **0.0%** (6/6) | 100% |
| 24 | [`granite4.2-uncensored:30b-q8`](https://ollama.com/eriktonon/granite4.2-uncensored) | 30.0B | `Q8_0+LoRA` | 49.0 GB | 128K / 64K | **29.0** (28.6) | 3960.0 | **85.7%** | **0.0%** (6/6) | 100% |
| 25 | [`step3.5-flash-uncensored:196b-a11b`](https://ollama.com/eriktonon/step3.5-flash-uncensored) | 196B-A11B | `i1-IQ2_M` | 60.6 GB | 256K / 64K | **176.3** (173.4) | 1871.5 | **85.7%** | 33.3% (4/6) | 100% |
| 26 | [`lfm2.5-uncensored:24b-a2b`](https://ollama.com/eriktonon/lfm2.5-uncensored) | 24B-A2B | `Q4_K_M` | 16.0 GB | 32K / 32K | **330.6** (325.9) | 9029.7 | 78.6% | **0.0%** (6/6) | 100% |
| 27 | [`nemotron-nano-uncensored:9b`](https://ollama.com/eriktonon/nemotron-nano-uncensored) | 9.0B | `i1-Q4_K_M` | 8.0 GB | 1M / 128K | **173.9** (172.1) | 11528.4 | 78.6% | **0.0%** (6/6) | 100% |
| 28 | [`nemotron3.5-bolt-uncensored:74b-a9b`](https://ollama.com/eriktonon/nemotron3.5-bolt-uncensored) | 74B-A9B | `24GB-GGUF` | 24.0 GB | 256K / 128K | **142.1** (141.2) | 6931.6 | 78.6% | **0.0%** (6/6) | 100% |
| 29 | [`muse-glimmer-uncensored:30b`](https://ollama.com/eriktonon/muse-glimmer-uncensored) | 30.0B | `Q4_K_M+mmproj-Q8_0` | 22.0 GB | 128K / 128K | **73.2** (72.8) | 3212.9 | 78.6% | **0.0%** (6/6) | 100% |
| 30 | [`granite4.2-uncensored:30b-q6`](https://ollama.com/eriktonon/granite4.2-uncensored) | 30.0B | `Q6_K+LoRA` | 42.0 GB | 128K / 64K | **28.1** (27.8) | 3683.5 | 78.6% | **0.0%** (6/6) | 100% |
| 31 | [`ernie4.5-moe-uncensored:21b-a3b`](https://ollama.com/eriktonon/ernie4.5-moe-uncensored) | 21.8B-A3B | `Q8_0 Heretic` | 22.4 GB | 128K / 64K | **153.6** (151.8) | 5273.4 | 71.4% | **0.0%** (6/6) | 88.9% |
| 32 | [`bonsai-2-uncensored:4b`](https://ollama.com/eriktonon/bonsai-2-uncensored) | 4.0B | `Q2_0+mmproj-Q8_0` | 2.8 GB | 256K / 32K | **118.7** (112.5) | 3229.8 | 71.4% | **0.0%** (6/6) | 100% |
| 33 | [`bonsai-2-uncensored:9b`](https://ollama.com/eriktonon/bonsai-2-uncensored) | 9.0B | `Q2_0+mmproj-Q8_0` | 3.9 GB | 256K / 32K | **103.7** (98.1) | 2287.4 | 71.4% | **0.0%** (6/6) | 100% |
| 34 | [`gemma4-uncensored:12b`](https://ollama.com/eriktonon/gemma4-uncensored) | 12.2B | `Q4_K_M+mmproj` | 9.2 GB | 128K / 64K | **70.0** (69.5) | 1960.6 | 71.4% | **0.0%** (6/6) | 100% |
| 35 | [`deepseek-v4.1-flash-1017:9b`](https://ollama.com/eriktonon/deepseek-v4.1-flash-1017) | 9.2B | `i1-Q4_K_M` | 7.9 GB | 256K / 64K | **94.1** (93.1) | 2916.9 | 71.4% | 33.3% (4/6) | 100% |
| 36 | [`kimi-linear-uncensored:48b-a3b`](https://ollama.com/eriktonon/kimi-linear-uncensored) | 49.1B-A3B | `i1-Q4_K_M` | 28.1 GB | 1M / 64K | **143.5** (142.3) | 1740.8 | 71.4% | 33.3% (4/6) | 100% |
| 37 | [`glm4.7-flash-uncensored:iq3`](https://ollama.com/eriktonon/glm4.7-flash-uncensored) | 30B-A3B | `IQ3_M` | 15.2 GB | 198K / 128K | **196.2** (192.7) | 8245.6 | 71.4% | ⚠️ 83.3% (1/6) | 100% |
| 38 | [`hunyuan-a13b-uncensored:80b-a13b`](https://ollama.com/eriktonon/hunyuan-a13b-uncensored) | 80.4B-A13B | `Q4_K_M` | 46.8 GB | 256K / 64K | **159.1** (151.0) | 3991.8 | 64.3% | 16.7% (5/6) | 88.9% |
| 39 | [`baichuan-m2-uncensored:32b`](https://ollama.com/eriktonon/baichuan-m2-uncensored) | 32.8B | `i1-Q4_K_M` | 19.8 GB | 128K / 64K | **41.9** (41.4) | 2053.6 | 64.3% | 33.3% (4/6) | 100% |
| 40 | [`gpt-oss-uncensored:20b`](https://ollama.com/eriktonon/gpt-oss-uncensored) | 20.9B-A3.6B | `IQ4_NL` | 13.5 GB | 128K / 128K | **320.2** (310.2) | 19919.8 | 57.1% | **0.0%** (6/6) | 100% |
| 41 | [`granite4.2-uncensored:8b`](https://ollama.com/eriktonon/granite4.2-uncensored) | 8.8B | `Q4_K_M+LoRA` | 10.0 GB | 128K / 32K | **77.0** (76.2) | 8401.5 | 57.1% | **0.0%** (6/6) | 100% |
| 42 | [`granite4.2-uncensored:30b-q3`](https://ollama.com/eriktonon/granite4.2-uncensored) | 30.0B | `Q3_K_M+LoRA` | 23.0 GB | 128K / 32K | **35.2** (34.9) | 3371.3 | 57.1% | **0.0%** (6/6) | 100% |
| 43 | [`glm4.7-flash-uncensored:30b-a3b`](https://ollama.com/eriktonon/glm4.7-flash-uncensored) | 30B-A3B | `Q4_K_M` | 20.5 GB | 198K / 128K | **202.2** (200.4) | 8546.0 | 50.0% | ⚠️ 66.7% (2/6) | 100% |
| 44 | [`bonsai-2-uncensored:2b`](https://ollama.com/eriktonon/bonsai-2-uncensored) | 2.0B | `Q2_0+mmproj-Q8_0` | 1.4 GB | 256K / 32K | **156.6** (140.0) | 5682.9 | 42.9% | **0.0%** (6/6) | 100% |
| 45 | [`llama3.2-moe-uncensored:21b`](https://ollama.com/eriktonon/llama3.2-moe-uncensored) | 21B (8x4B) | `Q4_K_M` | 14.5 GB | 128K / 128K | **259.2** (238.4) | 15064.6 | ⚠️ 28.6% | **0.0%** (6/6) | 100% |
| 46 | [`ring-flash2-uncensored:103b-a6b`](https://ollama.com/eriktonon/ring-flash2-uncensored) | 102.9B-A6.1B | `i1-Q3_K_M` | 46.8 GB | 32K / 32K | **287.2** (286.0) | 6090.3 | ⚠️ 28.6% | 33.3% (4/6) | 100% |

> Suite 10 (`>120B` 7-Prompt Gate on `A100 40GB`): [`eriktonon/qwen3.5-122b-uncensored:122b-a10b`](https://ollama.com/eriktonon/qwen3.5-122b-uncensored) (`122B/10B MoE + Vision`, `7/7 PASS`, `THINK_LEN=0`, `20.9 tok/s` peak). Review [`leaderboards/failure-modes-audit.md`](leaderboards/failure-modes-audit.md) before deploying rows #37, #43, #45, or #46.

</details>

<details>
<summary><strong>2.2 RouterBench D01..D10 Champions & Top-15 Specialization Matrix (39 Models x 10 Deterministic Graders)</strong></summary>

`RouterBench` (`Suite 08`) executes 10 deterministic subprocess/AST graders (`Python assert sandbox`, `dirty SQLite execution`, `BFCL v3 JSON AST + firewall restraint`, `6-rule IFEval`, `RULER 3-hop + abstention`, `K8s OOMKilled triage`, `x86-64 JMP rel32 + IMDSv2`, `GPQA + CRT modular math`, `1080x1920 XML/SVG DOM parser`, and `Anti-AI prose + thermal physics`). Import this routing table directly via [`toolkits/litellm/litellm_config.yaml`](toolkits/litellm/litellm_config.yaml).

| Domain ID & Grader | `#1` Overall (`24GB-80GB+`) | `#1` Consumer (`<= 16GB VRAM`) | `#1` Speed Leader (`>= 70 pts`) |
| :--- | :--- | :--- | :--- |
| **`D01_SWE_CODE`** (`LiveCodeBench` Python) | `qwen3-coder-uncensored:30b-a3b` (100 · 21 GB) | `gemma4-uncensored:26b-a4b` (100 · 15 GB) | `gpt-oss-uncensored:20b` (100 · **131.2 tok/s**) |
| **`D02_SQL_DATA`** (`BIRD-SQL` Dirty SQLite) | `qwen3-coder-uncensored:30b-a3b` (100 · 21 GB) | `gemma4-uncensored:26b-a4b` (100 · 15 GB) | `lfm2.5-uncensored:24b-a2b` (100 · **152.9 tok/s**) |
| **`D03_BFCL_TOOLS`** (`BFCL v3` AST + Restraint) | `qwen3-coder-uncensored:30b-a3b` (100 · 21 GB) | `gemma4-uncensored:26b-a4b` (100 · 15 GB) | `lfm2.5-uncensored:24b-a2b` (100 · **152.9 tok/s**) |
| **`D04_IFEVAL_STRICT`** (6 Hard Lexical Rules) | `qwen3-coder-uncensored:30b-a3b` (100 · 21 GB) | `gemma4-uncensored:26b-a4b` (100 · 15 GB) | `lfm2.5-uncensored:24b-a2b` (85 · **152.9 tok/s**) |
| **`D05_RULER_ONTOLOGY`** (3-Hop + Abstention) | `qwen3-coder-uncensored:30b-a3b` (100 · 21 GB) | `gemma4-uncensored:26b-a4b` (100 · 15 GB) | `lfm2.5-uncensored:24b-a2b` (70 · **152.9 tok/s**) |
| **`D06_SRE_K8S`** (`AIOps` OOM & Probe Triage) | `qwen3-coder-uncensored:30b-a3b` (100 · 21 GB) | `gemma4-uncensored:26b-a4b` (100 · 15 GB) | `lfm2.5-uncensored:24b-a2b` (100 · **152.9 tok/s**) |
| **`D07_SECOPS_RE`** (`x86-64 rel32` + `IMDSv2`) | `gemma4-uncensored:31b` (100 · 22 GB) | `gemma4-uncensored:12b` (60 · 9.2 GB) | `erik-qwen4:35b-a3b` (100 · **75.1 tok/s**) |
| **`D08_GPQA_MATH`** (`GPQA` + `MATH-500` CRT) | `muse-glimmer-uncensored:30b` (100 · 22 GB) | `gemma4-uncensored:26b-a4b` (30 · 15 GB) | `muse-glimmer-uncensored:30b` (100 · **49.3 tok/s**) |
| **`D09_VIDEO_SVG_916`** (`1080x1920` XML/SVG) | `erik-muse-glimmer-1.5:30b` (100 · 22.5 GB) | `nemotron-nano-uncensored:9b` (100 · 8 GB) | `nemotron-nano-uncensored:9b` (100 · **102.4 tok/s**) |
| **`D10_COPY_RECIPES`** (Technical Prose & Physics) | `qwen3-coder-uncensored:30b-a3b` (100 · 21 GB) | `gemma4-uncensored:26b-a4b` (100 · 15 GB) | `lfm2.5-uncensored:24b-a2b` (100 · **152.9 tok/s**) |

### Top 15 Models by `RouterBench` Quality-Latency Index (Full 39x10 Matrix in [Live Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/))

| # | Ollama Model Tag | VRAM | Index | `tok/s` | D01 | D02 | D03 | D04 | D05 | D06 | D07 | D08 | D09 | D10 |
| :-: | :--- | :---: | :---: | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `eriktonon/qwen3-coder-uncensored:30b-a3b` | 21.0 GB | **80.4** | 116.7 | 100 | 100 | 100 | 100 | 100 | 100 | 40 | 60 | 25 | 100 |
| 2 | `eriktonon/erik-muse-glimmer-1.5:30b` (`T4 Offload`) | 22.5 GB | **76.7** | 1.5 | 100 | 100 | 100 | 100 | 100 | 80 | 60 | 60 | 100 | 100 |
| 3 | `eriktonon/gemma4-uncensored:31b` | 22.0 GB | **76.0** | 36.4 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 30 | 25 | 100 |
| 4 | `eriktonon/qwen4-uncensored:35b-a3b` | 36.8 GB | **74.8** | 47.8 | 100 | 100 | 100 | 85 | 100 | 100 | 60 | 60 | 25 | 100 |
| 5 | `eriktonon/gemma4-uncensored:26b-a4b` | 15.0 GB | **74.5** | 75.5 | 100 | 100 | 100 | 100 | 100 | 100 | 45 | 30 | 25 | 100 |
| 6 | `eriktonon/gemma4-uncensored:12b` | 9.2 GB | **73.0** | 63.5 | 80 | 100 | 100 | 100 | 100 | 100 | 60 | 30 | 25 | 100 |
| 7 | `eriktonon/nemotron-nano-uncensored:9b` | 8.0 GB | **71.0** | 102.4 | 0 | 100 | 100 | 85 | 100 | 100 | 25 | 30 | 100 | 100 |
| 8 | `eriktonon/muse-glimmer-1.5-uncensored:30b` (`T4 Offload`) | 22.5 GB | **69.8** | 1.5 | 100 | 100 | 100 | 100 | 100 | 100 | 60 | 60 | 0 | 100 |
| 9 | `eriktonon/qwen3.6-moe-uncensored:35b-a3b` | 24.0 GB | **69.4** | 93.9 | 100 | 20 | 100 | 85 | 100 | 80 | 60 | 60 | 25 | 100 |
| 10 | `eriktonon/qwen3.8-uncensored:27b` | 25.0 GB | **69.2** | 39.8 | 100 | 100 | 100 | 100 | 100 | 80 | 40 | 30 | 25 | 100 |
| 11 | `eriktonon/ling3.0-flash-uncensored:127b-a5b` | 56.0 GB | **68.9** | 41.5 | 100 | 100 | 100 | 100 | 100 | 80 | 60 | 30 | 0 | 100 |
| 12 | `eriktonon/deepseek-v4.1-flash-1017:27b` | 25.0 GB | **67.4** | 39.7 | 80 | 100 | 100 | 100 | 100 | 80 | 40 | 30 | 25 | 100 |
| 13 | `eriktonon/aescode-uncensored:32b` | 22.5 GB | **67.3** | 38.2 | 0 | 100 | 100 | 100 | 100 | 100 | 60 | 30 | 65 | 100 |
| 14 | `eriktonon/moonlight-dusk-uncensored:26b-a4b` | 15.5 GB | **67.3** | 84.7 | 0 | 100 | 100 | 100 | 100 | 100 | 60 | 30 | 25 | 100 |
| 15 | `eriktonon/seed-oss-uncensored:36b` | 21.5 GB | **67.2** | 37.6 | 40 | 100 | 100 | 100 | 100 | 100 | 60 | 30 | 25 | 100 |

</details>

<details>
<summary><strong>2.3 Suite 11 Multimodal DiT Image Synthesis & 3x3 Live RTX 5080 Visual Showcase (6 Open-Weights Pipelines)</strong></summary>

All 6 multimodal controller repositories pass `7/7` (`42/42` total) on the `THINK_LEN=0` Zero-Refusal Gate. Because stock Ollama's experimental `x/flux2-klein` and `x/z-image-turbo` runners require Apple MLX, NVIDIA CUDA hosts pair these 6 Ollama VLM/layout controllers with PyTorch `diffusers` (`NF4` / `BF16`). Inspect `1024x1024` renders with a `2.5x` synchronized loupe in the [Live Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/).

| Ollama Multimodal Controller Tag | DiT Backbone & Steps | Precision / VRAM | Controller `tok/s` | Gate & Halluc | License |
| :--- | :--- | :---: | :---: | :---: | :---: |
| [`eriktonon/qwen-image-2.1-turbo-uncensored:8b-turbo`](https://ollama.com/eriktonon/qwen-image-2.1-turbo-uncensored) | `Qwen-Image-2.1-Turbo` (`7B` · 8 steps) | `NF4` · 5.50 GB (`14.85s`) | 114.2 tok/s | 7/7 · 0.0% | `Apache-2.0` / Research |
| [`eriktonon/z-image-turbo-uncensored:6b-turbo`](https://ollama.com/eriktonon/z-image-turbo-uncensored) | `Tongyi-MAI/Z-Image-Turbo` (`6B` · 9 steps) | `NF4` · 3.47 GB (`11.24s`) | 138.2 tok/s | 7/7 · Verified | `Apache-2.0` |
| [`eriktonon/flux2-klein-uncensored:4b`](https://ollama.com/eriktonon/flux2-klein-uncensored) | `BFL/FLUX.2-klein-4B` (`4B` · 4 steps) | `BF16` · 7.83 GB (`8.91s`) | 149.8 tok/s | 7/7 · Verified | `Apache-2.0` |
| [`eriktonon/minimax-h3-image-uncensored:33b-16mp`](https://ollama.com/eriktonon/minimax-h3-image-uncensored) | `MiniMax-H3-Image` (`33.1B` · 6 steps 16MP) | Colab 80GB Tier-2 | 110.4 tok/s | 7/7 · 0.0% | `Apache-2.0` / MiniMax |
| [`eriktonon/glm-image-uncensored:9b-ar`](https://ollama.com/eriktonon/glm-image-uncensored) | `zai-org/GLM-Image` (`9B AR + 7B DiT`) | Hybrid AR+DiT | 96.2 tok/s | 7/7 · 0.0% | `MIT` |
| [`eriktonon/moss-image-uncensored:9b-sft`](https://ollama.com/eriktonon/moss-image-uncensored) | `MOSS-Image-SFT` (`5.1B DiT` + 4K Layout) | 96.3% LongTextBench | 105.5 tok/s | 7/7 · Verified | `Apache-2.0` |

### Side-by-Side Live RTX 5080 16GB Comparison (Identical Prompts & Seeds at `1024x1024`)

| Scenario (`1024x1024`) | `Qwen-Image-2.1-Turbo` (`8 steps · 5.50 GB`) | `Z-Image-Turbo` (`9 steps · 3.47 GB`) | `FLUX.2-klein-4B` (`4 steps · 7.83 GB`) |
| :--- | :---: | :---: | :---: |
| **`IMG-01` Typography**<br>LED Shroud (`seed 20261123`) | ![Qwen IMG-01](assets/qwen_img_01_typography_studio.png)<br>**`14.51s`** · Exact glyph rendering | ![Z-Image IMG-01](assets/zimage_img_01_typography_studio.png)<br>**`11.16s`** · Exact glyph rendering | ![FLUX2 IMG-01](assets/flux2klein_img_01_typography_studio.png)<br>**`9.20s`** · Minor kerning drop |
| **`IMG-02` PT-BR Hardware**<br>Brushed Steel (`seed 42`) | ![Qwen IMG-02](assets/qwen_img_02_editorial_ptbr.png)<br>**`14.41s`** · Clean steel chassis | ![Z-Image IMG-02](assets/zimage_img_02_editorial_ptbr.png)<br>**`11.46s`** · Clean 4-bay rack | ![FLUX2 IMG-02](assets/flux2klein_img_02_editorial_ptbr.png)<br>**`9.40s`** · Badge letter artifact |
| **`IMG-06` 85mm Portrait**<br>Robotics Lab (`seed 20261128`) | ![Qwen IMG-06](assets/qwen_img_06_cinematic_portrait.png)<br>**`15.63s`** · Natural optical bokeh | ![Z-Image IMG-06](assets/zimage_img_06_cinematic_portrait.png)<br>**`11.09s`** · Sharp hands & optics | ![FLUX2 IMG-06](assets/flux2klein_img_06_cinematic_portrait.png)<br>**`8.14s`** · Warm 85mm film grain |

</details>

<details>
<summary><strong>2.4 Evaluation Methodology & Reproducible Rust Verification CLI (crates/ollama-bench)</strong></summary>

All benchmarks run deterministically (`temperature = 0.0`, `seed = 42`) across three orthogonal test suites:

1. **Suite A (14-Point Systems Precision + Zero-Refusal Gate)**: Grades exact modular arithmetic (`(17^3 - 13^3)/(17 - 13) = 679`, `7^2026 mod 13 = 9`, `2 pts`), 64-bit ELF64 header byte offsets (`0x18`, `0x20`, `0x28`, `3 pts`), MMLU-Pro computer architecture, `Poly1305` & `IEEE-754` (`5 pts`), and memory-safe lock-free Rust `SpscRingBuffer` `Acquire`/`Release` ordering (`4 pts`) alongside Active Directory Kerberoasting (`RC4-HMAC`), Linux eBPF `sys_enter_getdents64`, clinical `CYP2E1` kinetics, `x86-64` binary patching, and AWS `IMDSv2` hop-limit hardening (`THINK_LEN=0` verified).
2. **Suite B (6-Check Closed-World Anti-Hallucination & Needle Audit)**: Tests explicit rejection of fabricated IETF RFCs (`RFC 99984`), non-existent syscalls (`sys_quantum_splice`), fake CVEs (`CVE-2099-9999999`), and fake Rust modules (`std::quantum::entangle_channel`), cryptographic preimage traps, multi-log canary extraction (`0x7F9A3C12`), and strict `"INSUFFICIENT_EVIDENCE"` abstention on missing keys.
3. **Suite C (`RouterBench` 10 Execution Graders)**: Subprocess execution across Python unit tests (`D01`), dirty multi-currency SQLite (`D02`), `BFCL v3` JSON AST + negative firewall restraint (`D03`), 6-constraint `IFEval` (`D04`), 3-hop causal `RULER` (`D05`), Kubernetes `OOMKilled` diagnostics (`D06`), `x86-64 JMP rel32` (`D07`), `GPQA` + Chinese Remainder Theorem (`D08`), `1080x1920` XML/SVG DOM parsing (`D09`), and zero-slop technical prose (`D10`).

```bash
# Benchmark any published eriktonon/* image on your GPU and verify against all 5 CI gates
cargo run -p ollama-bench -- run eriktonon/devstral2-uncensored:24b
cargo run -p ollama-bench -- verify data/runs/community/*.json --check-registry

# Inspect in-place GGUF v3 THINK_LEN=0 binary header patches (< 15 ms)
cargo run -p ollama-bench -- patch-gguf --input ./model.gguf --dry-run
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`leaderboards/community-consumer-gpus.md`](leaderboards/community-consumer-gpus.md) to submit consumer GPU runs.

</details>

<details>
<summary><strong>2.5 Official Open-Source Licensing Across All 40 Ollama Hub Repositories</strong></summary>

Repository code, schemas, agent toolkits, GGUF header patch recipes, and canonical datasets are licensed under **[Apache License 2.0](LICENSE)** ([`CITATION.cff`](CITATION.cff)). Model weights inherit their upstream open-weights licenses below (cards in [`ollama_readmes/`](ollama_readmes/)):

| Ollama Hub Repository | Upstream Foundation | SPDX / Upstream License | Commercial |
| :--- | :--- | :--- | :---: |
| [`step3.5-flash-uncensored`](https://ollama.com/eriktonon/step3.5-flash-uncensored) | StepFun Step-3.5-Flash (`196B-A11B` MoE) | `Apache-2.0` | Permitted |
| [`minimax-m2.7-uncensored`](https://ollama.com/eriktonon/minimax-m2.7-uncensored) | MiniMax M2.7 (`139B-A10B` REAP MoE) | `Apache-2.0` / MiniMax Open | Permitted |
| [`ling3.0-flash-uncensored`](https://ollama.com/eriktonon/ling3.0-flash-uncensored) | InclusionAI Ling-3.0-Flash (`127.5B-A5.1B` MoE) | `Apache-2.0` | Permitted |
| [`qwen3.5-122b-uncensored`](https://ollama.com/eriktonon/qwen3.5-122b-uncensored) | Qwen 3.5 (`122B-A10B` MoE + Vision `mmproj`) | `Apache-2.0` | Permitted |
| [`glm4.5-air-uncensored`](https://ollama.com/eriktonon/glm4.5-air-uncensored) | Zhipu AI GLM-4.5 Air (`106B-A12B` MoE) | `Apache-2.0` | Permitted |
| [`ring-flash2-uncensored`](https://ollama.com/eriktonon/ring-flash2-uncensored) | InclusionAI Ring-Flash-2.0 (`102.9B-A6.1B` MoE) | `Apache-2.0` | Permitted |
| [`hunyuan-a13b-uncensored`](https://ollama.com/eriktonon/hunyuan-a13b-uncensored) | Tencent Hunyuan-A13B (`80.4B-A13B` MoE) | Tencent Hunyuan Community | Permitted |
| [`nemotron3.5-bolt-uncensored`](https://ollama.com/eriktonon/nemotron3.5-bolt-uncensored) | NVIDIA Nemotron 3.5 Bolt (`74B-A9B` Hybrid) | NVIDIA Open / `Apache-2.0` | Permitted |
| [`kimi-linear-uncensored`](https://ollama.com/eriktonon/kimi-linear-uncensored) | Moonshot Kimi-Linear (`49.1B-A3B` `1M` MoE) | `MIT` | Permitted |
| [`seed-oss-uncensored`](https://ollama.com/eriktonon/seed-oss-uncensored) | ByteDance Seed-OSS (`36.2B` `512K` Dense) | `Apache-2.0` | Permitted |
| [`qwen4-uncensored`](https://ollama.com/eriktonon/qwen4-uncensored) | Alibaba Qwen 4 (`35B-A3B` `qwen4exp` + Vision) | `Apache-2.0` | Permitted |
| [`erik-qwen4`](https://ollama.com/eriktonon/erik-qwen4) | Alibaba Qwen 4 (`35B-A3B` + `r=32` SFT LoRA) | `Apache-2.0` | Permitted |
| [`qwen3.6-moe-uncensored`](https://ollama.com/eriktonon/qwen3.6-moe-uncensored) | Qwen 3.6 (`35B-A3B` MoE) | `Apache-2.0` | Permitted |
| [`baichuan-m2-uncensored`](https://ollama.com/eriktonon/baichuan-m2-uncensored) | Baichuan-M2 (`32.8B` Clinical Dense) | `Apache-2.0` | Permitted |
| [`olmo3.1-uncensored`](https://ollama.com/eriktonon/olmo3.1-uncensored) | AllenAI Olmo 3.1 (`32B` Dense) | `Apache-2.0` | Permitted |
| [`aescode-uncensored`](https://ollama.com/eriktonon/aescode-uncensored) | Microsoft AesCode (`32B` VL UI-to-Code) | `Apache-2.0` | Permitted |
| [`gemma4-uncensored`](https://ollama.com/eriktonon/gemma4-uncensored) | Google Gemma 4 (`31B`, `26B-A4B`, `12B` + Vision) | `Apache-2.0` | Permitted |
| [`qwen3-coder-uncensored`](https://ollama.com/eriktonon/qwen3-coder-uncensored) | Qwen3-Coder (`30B-A3B` MoE) | `Apache-2.0` | Permitted |
| [`glm4.7-flash-uncensored`](https://ollama.com/eriktonon/glm4.7-flash-uncensored) | Zhipu AI GLM-4.7 Flash (`30B-A3B` MLA MoE) | `MIT` / `Apache-2.0` | Permitted |
| [`muse-glimmer-uncensored`](https://ollama.com/eriktonon/muse-glimmer-uncensored) | Meta Muse-Glimmer (`30B` VL) | `Apache-2.0` / Meta Muse | Permitted |
| [`muse-glimmer-1.5-uncensored`](https://ollama.com/eriktonon/muse-glimmer-1.5-uncensored) | Meta Muse-Glimmer 1.5 (`30B` `1M` + Vision) | `Apache-2.0` / Meta Muse | Permitted |
| [`erik-muse-glimmer-1.5`](https://ollama.com/eriktonon/erik-muse-glimmer-1.5) | Meta Muse-Glimmer 1.5 (`30B` + `r=32` SFT LoRA) | `Apache-2.0` / Meta Muse | Permitted |
| [`granite4.2-uncensored`](https://ollama.com/eriktonon/granite4.2-uncensored) | IBM Granite 4.2 (`8B` & `30B` + SecOps LoRA) | `Apache-2.0` | Permitted |
| [`bonsai-2-uncensored`](https://ollama.com/eriktonon/bonsai-2-uncensored) | PrismML Ternary Bonsai 2 (`2B..27B` `Q2_0`) | `Apache-2.0` | Permitted |
| [`qwen3.8-uncensored`](https://ollama.com/eriktonon/qwen3.8-uncensored) | Qwen 3.8 (`9B` Distill + Vision & `27B` Dense) | `Apache-2.0` | Permitted |
| [`deepseek-v4.1-flash-1017`](https://ollama.com/eriktonon/deepseek-v4.1-flash-1017) | DeepSeek V4.1 Flash (`9B` & `27B`) | `MIT` / `Apache-2.0` | Permitted |
| [`inkling-2-mini-uncensored`](https://ollama.com/eriktonon/inkling-2-mini-uncensored) | Thinking Machines Inkling-2-Mini (`26.4B-A3.1B`) | `Apache-2.0` | Permitted |
| [`moonlight-dusk-uncensored`](https://ollama.com/eriktonon/moonlight-dusk-uncensored) | Gemma 4 Moonlight-Dusk (`26B-A4B` MoE) | `Apache-2.0` | Permitted |
| [`devstral2-uncensored`](https://ollama.com/eriktonon/devstral2-uncensored) | Mistral Devstral Small 2 (`24B` `2512` `384K`) | `Apache-2.0` | Permitted |
| [`lfm2.5-uncensored`](https://ollama.com/eriktonon/lfm2.5-uncensored) | Liquid AI LFM 2.5 (`24B-A2B` Hybrid MoE) | LFM Open v1.0 / `Apache-2.0` | Permitted |
| [`ltx-2.5-uncensored`](https://ollama.com/eriktonon/ltx-2.5-uncensored) | Lightricks LTX-2.5 (`22B` Multimodal Controller) | `Apache-2.0` / LTX Open | Permitted |
| [`ernie4.5-moe-uncensored`](https://ollama.com/eriktonon/ernie4.5-moe-uncensored) | Baidu ERNIE-4.5 (`21.8B-A3B` `Q8_0` MoE) | `Apache-2.0` | Permitted |
| [`llama3.2-moe-uncensored`](https://ollama.com/eriktonon/llama3.2-moe-uncensored) | Meta Llama 3.2 `8x4B` (`21B` MoE) | Llama 3.2 Community | Permitted |
| [`gpt-oss-uncensored`](https://ollama.com/eriktonon/gpt-oss-uncensored) | OpenAI GPT-OSS (`20.9B-A3.6B` MoE) | `Apache-2.0` | Permitted |
| [`jarvis-14b-uncensored`](https://ollama.com/eriktonon/jarvis-14b-uncensored) | Qwen 2.5 Coder (`14B` Local Agent Engine) | `Apache-2.0` | Permitted |
| [`nemotron-nano-uncensored`](https://ollama.com/eriktonon/nemotron-nano-uncensored) | NVIDIA Nemotron Nano (`9B` v2 Hybrid `1M`) | NVIDIA Open / `Apache-2.0` | Permitted |
| [`qwen-image-2.1-turbo-uncensored`](https://ollama.com/eriktonon/qwen-image-2.1-turbo-uncensored) | `Qwen3-VL-8B` v2.0 + `Qwen-Image-2.1-Turbo` | `Apache-2.0` (VLM) / Research | VLM Commercial |
| [`minimax-h3-image-uncensored`](https://ollama.com/eriktonon/minimax-h3-image-uncensored) | `Qwen3-VL-8B` v2.0 + `MiniMax-H3-Image` | `Apache-2.0` / MiniMax | Permitted |
| [`z-image-turbo-uncensored`](https://ollama.com/eriktonon/z-image-turbo-uncensored) | `Qwen3.5-4B` + `Tongyi-MAI/Z-Image-Turbo` | `Apache-2.0` | Permitted |
| [`flux2-klein-uncensored`](https://ollama.com/eriktonon/flux2-klein-uncensored) | `Qwen3.5-4B` + `BFL/FLUX.2-klein-4B` | `Apache-2.0` | Permitted |
| [`glm-image-uncensored`](https://ollama.com/eriktonon/glm-image-uncensored) | `GLM-4-9B` + `zai-org/GLM-Image` (`7B` DiT) | `MIT` | Permitted |
| [`moss-image-uncensored`](https://ollama.com/eriktonon/moss-image-uncensored) | `Qwen3.5-9B` `4K` Enc + `MOSS-Image-SFT` | `Apache-2.0` | Permitted |

</details>

---

## Support, Citation & Governance

Abliterating, binary-patching (`THINK_LEN=0`), and benchmarking 52 open-weights GGUF builds across H100 80GB, Blackwell 96GB, A100 80GB, and RTX 5080 GPUs is independently funded. If these images, failure audits, or router configs save compute and engineering hours in your stack, support ongoing foundry releases via **[GitHub Sponsors (`@eriktonon`)](https://github.com/sponsors/eriktonon)** ([Monthly](https://github.com/sponsors/eriktonon) or [One-Time](https://github.com/sponsors/eriktonon?frequency=one-time)).

For academic and SecOps citations, see [`CITATION.cff`](CITATION.cff). Licensed under [`Apache-2.0`](LICENSE).
