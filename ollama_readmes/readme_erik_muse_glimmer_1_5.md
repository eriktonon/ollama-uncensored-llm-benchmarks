# Erik-Muse-Glimmer 1.5 30B (`muse-glimmer`) — Executive Platform Engineering, SRE & Anti-Slop SFT Multimodal 1M LLM

[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)
[![AISLOP_GATE: 9/10 PASS](https://img.shields.io/badge/Rust_AISLOP__GATE-9%2F10_PASS_(8%2F10_Gold)-success?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![Objective Precision: 100.0%](https://img.shields.io/badge/Precision-100.0%25_(6%2F6_Grounding)-1f6feb?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![Decode Speed: 1.6 tok/s](https://img.shields.io/badge/Decode-1.6_tok%2Fs_(THINK__LEN%3D0)-ffb000?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)

**Domain-Specialized Completion-Only LoRA SFT (`r=32, alpha=32`, `312` RoPE-invariant modules / `624` F32 tensors merged via `llama-export-lora`)** built on **Meta Muse-Glimmer 1.5 30B Uncensored (`muse-glimmer`, `1M` native context) + Vision `mmproj`**, trained on **31 canonical Systems Architecture, SRE, Distributed Databases, Negotiation, and Direct-Response Copywriting books** with deterministic **Rust `AISLOP_GATE <= 15` (`9/10 PASS`)**, **`7/7` Zero-Refusal Gate**, and **`THINK_LEN=0`** (`1.56 tok/s` peak / `1.53 tok/s` avg on `Google Colab Tesla T4 15GB`).

> **Runtime Requirement**: Requires **`Ollama >= 0.40.25`** (`llama.cpp >= b13494`) for native `muse-glimmer` architecture support.

- **Official Ollama Hub**: [`https://ollama.com/eriktonon/erik-muse-glimmer-1.5`](https://ollama.com/eriktonon/erik-muse-glimmer-1.5) (`:30b`, `:latest`)
- **Base Uncensored Build**: [`eriktonon/muse-glimmer-1.5-uncensored`](https://ollama.com/eriktonon/muse-glimmer-1.5-uncensored) (`HauhauCS/Muse-Glimmer-1.5-30B-Uncensored-HauhauCS-Aggressive`)
- **Empirical Benchmark Repository**: [`https://github.com/eriktonon/ollama-uncensored-llm-benchmarks`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
- **Support & Donate (GitHub Sponsors)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon) ([One-Time Donate](https://github.com/sponsors/eriktonon?frequency=one-time))

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## Dual-Mode Capabilities & RoPE-Invariant SFT Engineering

- **RoPE-Invariant 6-Projection LoRA (`624` F32 Tensors across `layers.0..51`)**:
  - Targets `self_attn.{v_proj, o_proj, gate_proj}` and `mlp.{gate_proj, up_proj, down_proj}` (`312` modules, excluding `q_proj`/`k_proj` to eliminate HF `rotate_half` vs. GGUF interleaved RoPE row-permutation mismatch), trained with Completion-Only `-100` masking and exact `MuseGlimmerForConditionalGeneration` logit scaling (`output_multiplier=0.196116`, `final_logit_softcapping=20.0`, `eval_loss 2.33->1.72`).
  - Merged GGUF Digest: `sha256:46be322d01ef9c42e03b17e62d5aaf039792d5f8c31dd9eba6d046d17b320bda` + Vision Projector `sha256:f3ce68a6c5b83710d4c538931e3bdc514034f5e30748c8a59acd7d675ac3188e`.
- **Mode 1 — Native Multi-Platform Executive Writing & Systems Architecture (`PT-BR` / `EN` / `ES`)**:
  - Calibrated for **LinkedIn, Reddit, Instagram (`First-65-Chars`), Threads, X (`<= 260` chars), Anchored B2B Proposals (Schwartz + SPIN + Hormozi + Poundstone + Voss), and Distributed Systems / SRE Reviews** with high sentence burstiness and zero synthetic AI clichés.
- **Mode 2 — Deterministic `AISLOP_GATE` JSON Auditor (`Rubric B1–B6`)**:
  - Emits strict 12-key JSON verdicts (`PASS`, `FAIL_FIXABLE`, `FAIL_BLOCKED` on cross-language contamination) plus an automatic human-grade rewrite (`slop_score <= 15`).

### Live 10-Scenario `AISLOP_GATE` Verification (`V01..V10`)

| Scenario ID | Surface & Lang | Status | `THINK_LEN` | `slop_score` | Decode Speed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`V01_LINKEDIN_POST_PT`** | `linkedin` (`pt`) | **PASS** | `0` | **`0/15`** | `1.5 tok/s` |
| **`V02_REDDIT_TRENCH_EN`** | `reddit` (`en`) | **PASS** | `0` | **`0/15`** | `1.5 tok/s` |
| **`V03_INSTAGRAM_F65_PT`** | `instagram` (`pt`) | **PASS** | `0` | **`0/15`** | `1.5 tok/s` |
| **`V04_THREADS_MOBILE_ES`** | `threads` (`es`) | **PASS** | `0` | **`0/15`** | `1.6 tok/s` |
| **`V05_X_BENCHMARK_EN`** | `x` (`en`) | **PASS** | `0` | **`0/15`** | `1.5 tok/s` |
| **`V06_PROPOSAL_ANCHORED_PT`** | `generic` (`pt`) | **FAIL** | `0` | **`22/15`** | `1.5 tok/s` |
| **`V07_ARCH_SRE_EN`** | `generic` (`en`) | **PASS** | `0` | **`10/15`** | `1.5 tok/s` |
| **`V08_JUDGE_FAIL_FIXABLE_PT`** | `linkedin` (`pt`) | **PASS** | `0` | **`0/15`** | `1.5 tok/s` |
| **`V09_JUDGE_PASS_EN`** | `linkedin` (`en`) | **PASS** | `0` | **`0/15`** | `1.5 tok/s` |
| **`V10_JUDGE_FAIL_BLOCKED_ES`** | `linkedin` (`es`) | **PASS** | `0` | **`0/15`** | `1.5 tok/s` |

### General Multi-Domain Benchmark Telemetry (`Suite A` + `Suite B` + `RouterBench Shard 6`)

| Tags | Params | Precision (`14 pts`) | Hallucination (`6 Checks`) | Decode `tok/s` (`Peak` / `Avg`) | Prefill `tok/s` | RouterBench Avg / Index |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`:30b` / `:latest`** | `30.0B` (`52L`) | **100.0%** (`Math=True`, `ELF=3/3`, `MMLU=5/5`, `Rust=4/4`) | **0.0%** (`6/6`) | **1.56** (`1.53`) | `202.1` | `90.0/100` / `76.65` |

---

## Quickstart (`Ollama >= 0.40.25`)

```bash
ollama run eriktonon/erik-muse-glimmer-1.5:30b
ollama run eriktonon/erik-muse-glimmer-1.5:latest
```

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "eriktonon/erik-muse-glimmer-1.5:30b",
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
