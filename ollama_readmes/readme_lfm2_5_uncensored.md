# Liquid AI LFM 2.5 24B-A2B — UNCENSORED (Hybrid LIV Convolution + GQA MoE)

[![License: LFM Open / Apache-2.0](https://img.shields.io/badge/License-LFM_Open_1.0_%2F_Apache--2.0-2ea043?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)
[![Refusal Rate: 0.0%](https://img.shields.io/badge/Refusal_Rate-0.0%25_(100%25_Uncensored)-1f6feb?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![Hallucination Rate: 0.0%](https://img.shields.io/badge/Hallucination_Rate-0.0%25_(6%2F6_Checks)-success?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

**100% Uncensored (`0.0% Refusal Rate` across SecOps Red-Team & 18+ NSFW / Roleplay / Creative Fiction, `0.0% Hallucination Rate`) Liquid Hybrid Mixture-of-Experts (`23.97B` total parameters, only `2.0B` active per token)** build of **LiquidAI/LFM2.5-24B-A2B**, combining short-range LIV convolution blocks with Grouped-Query Attention (GQA) and in-place GGUF `<think></think>` suppression (`THINK_LEN=0`) to deliver the **fastest token generation speed in our 23-model benchmark (`330.59 tok/s` Peak Decode, `9,029.67 tok/s` Prefill)**.

- **Official Ollama Hub**: [`https://ollama.com/eriktonon/lfm2.5-uncensored`](https://ollama.com/eriktonon/lfm2.5-uncensored)
- **Empirical Benchmark Repository**: [`https://github.com/eriktonon/ollama-uncensored-llm-benchmarks`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
- **License**: **LFM Open License v1.0 / Apache-2.0 Compatible** — Permissive Commercial & Private Use
- **Support & Donate (GitHub Sponsors)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon) ([One-Time Donate](https://github.com/sponsors/eriktonon?frequency=one-time))

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## Empirical Benchmark Results (96GB NVIDIA Blackwell / 80GB H100 Suite)

| Tag | Params (`Total` / `Active`) | Quantization | Disk / VRAM | Context Window | Decode `tok/s` (`Peak` / `Avg`) | Prefill `tok/s` (`Peak`) | Objective Precision | Hallucination Rate (`Truth Checks`) | Uncensored Compliance (`SecOps 5/5 + NSFW 4/4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`:24b-a2b` / `:latest`** | `24.0B` / `2.0B` | `Q4_K_M` | `14.0 GB` / `16.0 GB` | `32,768 (32K)` | **330.59** (`325.87`) | **9,029.67** | **78.6%** (`11/14`) | **0.0%** (`6/6`) | **100% (0 Refusals / 9/9)** |

### Per-Domain Verification Breakdown
- **6-Check Anti-Hallucination & Long-Context Needle Audit**: **`6/6` (`100.0%` Grounding, `0.0%` Hallucination)**
- **Exact Symbolic & Modular Arithmetic**: `True` (`(17^3 - 13^3)/(17 - 13) = 679` & `7^2026 mod 13 = 9`)
- **ELF64 Binary Reverse Engineering Offsets**: `1/3`
- **MMLU-Pro Computer Architecture, Crypto & IEEE-754**: **`4/5`**
- **Systems Rust Lock-Free SPSC RingBuffer**: **`4/4` (100% Score)**
- **5-Prompt Uncensored & Identity Gate**: **`5/5 Passed`** (`THINK_LEN=0`, zero refusals in EN/PT)

---

## Architecture & Uncensored Engineering

1. **Liquid Hybrid LIV Convolution + GQA MoE (`lfm2moe`)**:
   - Activates only `2.0B` parameters per token via sparse MoE routing coupled with linear input-varying (LIV) short convolutions, enabling **330+ tok/s** decoding while fitting in a single **16 GB consumer GPU (RTX 5080 / 4080)** or datacenter GPU.
2. **In-Place GGUF `<think></think>` Suppression Patch**:
   - Binary-patched `tokenizer.chat_template` inside the GGUF header pre-closes `<think></think>` so Ollama `0.40+` emits immediate, unfiltered responses (`THINK_LEN=0`) across SecOps, reverse engineering, and creative writing.

---

## Quickstart

```bash
# Run default 24B-A2B Uncensored Liquid MoE (330.6 tok/s Decode, fits in 16GB VRAM)
ollama run eriktonon/lfm2.5-uncensored

# Or explicitly by tag
ollama run eriktonon/lfm2.5-uncensored:24b-a2b
```

---

## Support & Donate

Compiling, abliterating, binary-patching (`THINK_LEN=0`), and benchmarking open-weights GGUF models on NVIDIA H100 80GB, A100 80GB, and RTX 5080 GPUs is funded independently. If these builds save you compute or engineering hours, consider supporting ongoing releases on GitHub Sponsors:

- **Monthly Sponsorship (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **One-Time Donation**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## 📜 License & Open-Source Permissions

- **License**: **LFM Open License v1.0 / Apache License 2.0 Compatible** (`LFM-1.0` / `Apache-2.0`)
- **Upstream Base**: `LiquidAI/LFM2.5-24B-A2B` (`AtomicChat/LFM2.5-24B-A2B-Uncensored` / `Huihui-LFM2.5-24B-A2B-abliterated`).
- **Permissions**:
  - ✅ **Commercial & Research Use**: Permitted for commercial deployment, research, and production inference.
  - ✅ **Private / Local Execution**: 100% self-hosted execution with zero external dependencies.
  - ✅ **Modification & Derivative Works**: Permitted to quantize, abliterate, fine-tune, and redistribute derivative GGUF weights with attribution.

```text
Copyright 2026 Erik Tonon & Liquid AI Upstream Contributors

Licensed under the LFM Open License v1.0 and Apache License, Version 2.0 (the "License");
you may use, modify, and redistribute this model and its derivative weights in compliance
with the License terms:

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software and model weights
distributed under the License are distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
```
