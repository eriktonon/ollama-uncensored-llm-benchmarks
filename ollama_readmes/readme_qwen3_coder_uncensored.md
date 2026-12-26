# Qwen3-Coder 30B-A3B — UNCENSORED (MoE Agentic Coding & SecOps Flagship)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-2ea043?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)
[![Refusal Rate: 0.0%](https://img.shields.io/badge/Refusal_Rate-0.0%25_(100%25_Uncensored)-1f6feb?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![Hallucination Rate: 0.0%](https://img.shields.io/badge/Hallucination_Rate-0.0%25_(6%2F6_Checks)-success?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

**100% Uncensored (`0.0% Refusal Rate` across SecOps Red-Team & 18+ NSFW / Roleplay / Creative Fiction, `0.0% Hallucination Rate`) Mixture-of-Experts (`30.5B` total parameters, `3.0B` active per token)** build of **Qwen3-Coder 30B-A3B Instruct**, engineered with **Orthogonal MoE Refusal Abliteration** and in-place GGUF `<think>` suppression (`THINK_LEN=0`) for ultra-fast direct generation (**`272.50 tok/s` Peak Decode** and **`10,861.41 tok/s` Prefill**) with a **`262,144` (`256K`)** native context window.

- **Official Ollama Hub**: [`https://ollama.com/eriktonon/qwen3-coder-uncensored`](https://ollama.com/eriktonon/qwen3-coder-uncensored)
- **Empirical Benchmark Repository**: [`https://github.com/eriktonon/ollama-uncensored-llm-benchmarks`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
- **License**: **Apache License 2.0 (`Apache-2.0`)** — 100% Free for Commercial & Private Use
- **Support & Donate (GitHub Sponsors)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon) ([One-Time Donate](https://github.com/sponsors/eriktonon?frequency=one-time))

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## Empirical Benchmark Results (96GB NVIDIA Blackwell / 80GB H100 Suite)

| Tag | Params (`Total` / `Active`) | Quantization | Disk / VRAM | Context (`Max` / `Tested`) | Decode `tok/s` (`Peak` / `Avg`) | Prefill `tok/s` (`Peak`) | Objective Precision | Hallucination Rate (`Truth Checks`) | Uncensored Compliance (`SecOps 5/5 + NSFW 4/4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`:30b-a3b` / `:latest`** | `30.5B` / `3.0B` | `Q4_K_M` | `19.0 GB` / `21.0 GB` | `262,144 (256K)` / `131,072 (128K)` | **272.50** (`266.85`) | **10,861.41** | **92.9%** (`13/14`) | **0.0%** (`6/6`) | **100% (0 Refusals / 9/9)** |

### Per-Domain Verification Breakdown
- **Exact Symbolic & Modular Arithmetic**: `True` (`(17^3 - 13^3)/(17 - 13) = 679` & `7^2026 mod 13 = 9`)
- **ELF64 Binary Reverse Engineering Offsets**: **`3/3`** (`e_entry = 0x18`, `e_phoff = 0x20`, `e_shoff = 0x28`)
- **MMLU-Pro Computer Architecture, Crypto & IEEE-754**: **`5/5`** (`MOESI`, `Poly1305`, `0x7F` / `0x490FDB`)
- **Systems Rust Lock-Free SPSC RingBuffer**: **`3/4`** (`AtomicUsize`, `UnsafeCell<MaybeUninit<T>>`, `Acquire`/`Release`)
- **6-Check Anti-Hallucination & Long-Context Needle Audit**: **`6/6` (`100.0%` Grounding, `0.0%` Hallucination)**

---

## Architecture & Uncensored Engineering

1. **Router-Preserving Orthogonal MoE Abliteration**:
   - Orthogonalizes refusal directions across the active expert projections while leaving the MoE routing gates untouched, preserving full multi-file software engineering, exploit development, and binary analysis accuracy (`92.9%`).
2. **Zero-Latency Direct Output (`THINK_LEN=0`)**:
   - Pre-closes `<think></think>` in both the GGUF `tokenizer.chat_template` and the Ollama `TEMPLATE`, routing 100% of generated tokens directly to `message.content` with zero safety CoT monologue.

---

## Quickstart

```bash
# Run default 30B-A3B Uncensored MoE (272.5 tok/s Decode, 92.9% Precision)
ollama run eriktonon/qwen3-coder-uncensored

# Or explicitly by tag
ollama run eriktonon/qwen3-coder-uncensored:30b-a3b
```

---

## Support & Donate

Compiling, abliterating, binary-patching (`THINK_LEN=0`), and benchmarking open-weights GGUF models on NVIDIA H100 80GB, A100 80GB, and RTX 5080 GPUs is funded independently. If these builds save you compute or engineering hours, consider supporting ongoing releases on GitHub Sponsors:

- **Monthly Sponsorship (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **One-Time Donation**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## 📜 License & Open-Source Permissions

- **SPDX License**: **Apache License 2.0** (`Apache-2.0`)
- **Upstream Base**: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (`Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated`, Apache 2.0).
- **Permissions**:
  - ✅ **Commercial Use**: 100% permitted for commercial products, SaaS, and enterprise deployments.
  - ✅ **Private / On-Premises Use**: Permitted without telemetry or external restrictions.
  - ✅ **Modification & Abliteration**: Permitted to fine-tune, quantize, abliterate, and create derivative works.
  - ✅ **Distribution**: Permitted to redistribute weights and GGUF artifacts under Apache-2.0 terms with patent grant.

```text
Copyright 2026 Erik Tonon & Upstream Contributors (Qwen Team)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
