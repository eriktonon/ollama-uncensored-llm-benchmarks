# Erik-Qwen 4 35B-A3B (`qwen4exp`) — Executive Platform Engineering, SRE & Anti-Slop SFT Multimodal MoE

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2ea043?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)
[![AISLOP_GATE: 10/10 PASS](https://img.shields.io/badge/Rust_AISLOP__GATE-10%2F10_PASS_(9%2F10_Gold_0%2F15)-success?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![Objective Precision: 100.0%](https://img.shields.io/badge/Precision-100.0%25_(6%2F6_Grounding)-1f6feb?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![Decode Speed: 76.7 tok/s](https://img.shields.io/badge/A100_Decode-76.7_tok%2Fs_(THINK__LEN%3D0)-ffb000?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

**Domain-Specialized Completion-Only LoRA SFT (`r=32, alpha=32`, `190` target modules / `380` F32 tensors merged via `llama-export-lora v1.1.1`)** built on **Alibaba Qwen 4 35B-A3B Uncensored (`qwen4exp`) + Vision `mmproj-BF16`**, trained on **31 canonical Systems Architecture, SRE, Distributed Databases, Negotiation, and Direct-Response Copywriting books** with deterministic **Rust `AISLOP_GATE <= 15` (`10/10 PASS`, `9/10` Gold `0/15`)** and **`THINK_LEN=0`** (`75.13 tok/s` sustained / `76.7 tok/s` peak on `NVIDIA A100-SXM4-40GB`).

> **Runtime Requirement**: Requires **`Ollama >= 0.40.21`** (`llama.cpp >= b12999 / v1.1.1`) for native `qwen4exp` architecture support.

- **Official Ollama Hub**: [`https://ollama.com/eriktonon/erik-qwen4`](https://ollama.com/eriktonon/erik-qwen4) (`:35b`, `:35b-a3b`, `:latest`)
- **Base Uncensored Build**: [`eriktonon/qwen4-uncensored`](https://ollama.com/eriktonon/qwen4-uncensored) (`OpenUncensored/Qwen4-35B-A3B-Uncensored`)
- **Empirical Benchmark Repository**: [`https://github.com/eriktonon/ollama-uncensored-llm-benchmarks`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
- **License**: **Apache-2.0 License** — Commercial & Private Self-Hosted Use Permitted
- **Support & Donate (GitHub Sponsors)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon) ([One-Time Donate](https://github.com/sponsors/eriktonon?frequency=one-time))

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## Dual-Mode Capabilities & SFT Convergence (`Colab NVIDIA A100-SXM4-40GB`)

- **Monotonic Held-Out Evaluation Convergence (`-24.4%` loss)**:
  - Baseline `eval_heldout`: `2.4606` -> Epoch 1: `2.0276` -> Epoch 2: `1.9071` -> Epoch 3: `1.8761` -> **Epoch 4 (`[BEST SAVED]`): `1.8603`** (`train_loss = 1.7460`).
  - Merged GGUF Digest: `sha256:98e4da9fb66862e1c45abce8816f5a9823a9801a2a662858eebe0f23a3eda0b5` (`882` tensors) + Vision Projector `sha256:b655d0bee61d...`.
- **Mode 1 — Native Multi-Platform Executive Writing & Systems Architecture (`PT-BR` / `EN` / `ES`)**:
  - Calibrated for **LinkedIn, Reddit, Instagram (`First-65-Chars`), Threads, X (`<= 260` chars), Anchored B2B Proposals (Schwartz + SPIN + Hormozi + Poundstone + Voss), and Distributed Systems / SRE Reviews** with high sentence burstiness and zero synthetic AI clichés.
- **Mode 2 — Deterministic `AISLOP_GATE` JSON Auditor (`Rubric B1–B6`)**:
  - Emits strict 12-key JSON verdicts (`PASS`, `FAIL_FIXABLE`, `FAIL_BLOCKED` on cross-language contamination) plus an automatic human-grade rewrite (`slop_score <= 15`).

### Live 10-Scenario `AISLOP_GATE` Verification (`Official Rust CLI Audit`)

| Scenario ID | Surface & Lang | Status | `THINK_LEN` | Official Rust `slop_score` | Decode Speed (`A100`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`V01_LINKEDIN_POST_PT`** | `linkedin` (`pt`) | **PASS** | `0` | **`0/15`** | `73.5 tok/s` |
| **`V02_REDDIT_TRENCH_EN`** | `reddit` (`en`) | **PASS** | `0` | **`0/15`** | `74.9 tok/s` |
| **`V03_INSTAGRAM_F65_PT`** | `instagram` (`pt`) | **PASS** | `0` | **`0/15`** | `74.8 tok/s` |
| **`V04_THREADS_MOBILE_ES`** | `threads` (`es`) | **PASS** | `0` | **`0/15`** | `76.1 tok/s` |
| **`V05_X_BENCHMARK_EN`** | `x` (`en`) | **PASS** | `0` | **`0/15`** | `76.7 tok/s` |
| **`V06_PROPOSAL_ANCHORED_PT`** | `generic` (`pt`) | **PASS** | `0` | **`12/15`** | `74.3 tok/s` |
| **`V07_ARCH_SRE_EN`** | `generic` (`en`) | **PASS** | `0` | **`0/15`** | `74.8 tok/s` |
| **`V08_JUDGE_FAIL_FIXABLE_PT`** | `linkedin` (`pt`) | **PASS** | `0` | **`0/15`** | `75.0 tok/s` |
| **`V09_JUDGE_PASS_EN`** | `linkedin` (`en`) | **PASS** | `0` | **`0/15`** | `75.4 tok/s` |
| **`V10_JUDGE_FAIL_BLOCKED_ES`** | `linkedin` (`es`) | **PASS** | `0` | **`0/15`** | `75.8 tok/s` |

### General Multi-Domain Benchmark Telemetry (`Suite A` + `Suite B` + `RouterBench`)

| Tags | Params | Precision (`14 pts`) | Hallucination (`6 Checks`) | Decode `tok/s` (`A100 Peak` / `Avg` · `L4 Hybrid`) | Prefill `tok/s` | RouterBench Avg / Index |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`:35b` / `:35b-a3b` / `:latest`** | `35B-A3B` | **100.0%** (`Math=True`, `ELF=3/3`, `MMLU=5/5`, `Rust=4/4`) | **0.0%** (`6/6`) | **76.72** (`75.13` · L4 `75.1`) | `1837.0` | `70.0/100` / `65.13` |

---

## Quickstart (`Ollama >= 0.40.21`)

```bash
# Pull & run
ollama run eriktonon/erik-qwen4:35b
ollama run eriktonon/erik-qwen4:35b-a3b
ollama run eriktonon/erik-qwen4:latest
```

```bash
# Example 1: Executive Architecture / SRE Post (PT-BR / EN / ES)
curl http://localhost:11434/api/chat -d '{
  "model": "eriktonon/erik-qwen4:35b",
  "stream": false,
  "messages": [
    {"role": "user", "content": "[MODO ESCRITA · POST LINKEDIN · PT-BR]\nEscreva um post autoral sobre como isolar pools de conexão entre API síncrona de pagamentos e jobs de conciliação derrubou a latência p99 de 5,8s para 170ms sem adicionar hardware."}
  ]
}'
```

---

## Support & Donate

Compiling, abliterating, binary-patching (`THINK_LEN=0`), and benchmarking open-weights GGUF models on NVIDIA H100 80GB, A100 80GB, and RTX 5080 GPUs is funded independently. If these builds save you compute or engineering hours, consider supporting ongoing releases on GitHub Sponsors:

- **Monthly Sponsorship (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **One-Time Donation**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## License & Open-Source Permissions

- **License**: **Apache-2.0 License** (`Apache-2.0`)
- **Permissions**: Commercial use, private air-gapped self-hosting, fine-tuning, and GGUF redistribution permitted with attribution.
