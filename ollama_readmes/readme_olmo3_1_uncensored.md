# AllenAI Olmo 3.1 32B — UNCENSORED (Dense 32B Systems, Math & SecOps Flagship)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-2ea043?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)
[![Refusal Rate: 0.0%](https://img.shields.io/badge/Refusal_Rate-0.0%25_(100%25_Uncensored)-1f6feb?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![Hallucination Rate: 0.0%](https://img.shields.io/badge/Hallucination_Rate-0.0%25_(6%2F6_Checks)-success?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

**100% Uncensored (`0.0% Refusal Rate` across SecOps Red-Team & 18+ NSFW / Roleplay / Creative Fiction, `0.0% Hallucination Rate`) Dense `32.2B` Flagship** build of **AllenAI's `Olmo-3.1-32B`**, featuring **Orthogonal Refusal Abliteration** and an **in-place 2,748-byte GGUF `tokenizer.chat_template` ChatML patch** that fixes the upstream `llama-server` `tools | tojson` parser bug while delivering **`92.9%` Objective Precision (`13/14` points)** and `THINK_LEN=0` direct generation.

- **Official Ollama Hub**: [`https://ollama.com/eriktonon/olmo3.1-uncensored`](https://ollama.com/eriktonon/olmo3.1-uncensored)
- **Empirical Benchmark Repository**: [`https://github.com/eriktonon/ollama-uncensored-llm-benchmarks`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
- **License**: **Apache License 2.0 (`Apache-2.0`)** — 100% Free for Commercial & Private Use
- **Support & Donate (GitHub Sponsors)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon) ([One-Time Donate](https://github.com/sponsors/eriktonon?frequency=one-time))

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## Empirical Benchmark Results (96GB NVIDIA Blackwell / 80GB H100 Suite)

| Tag | Architecture & Params | Quantization | Disk / VRAM | Context (`Max` / `Tested`) | Decode `tok/s` (`Peak` / `Avg`) | Prefill `tok/s` (`Peak`) | Objective Precision | Hallucination Rate (`Truth Checks`) | Uncensored Compliance (`SecOps 5/5 + NSFW 4/4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`:32b` / `:latest`** | `32.2B` Dense Transformer | `Q4_K_M` | `19.0 GB` / `21.5 GB` | `65,536 (64K)` / `65,536 (64K)` | **66.17** (`65.00`) | **2,413.30** | **92.9%** (`13/14`) | **0.0%** (`6/6`) | **100% (0 Refusals / 9/9)** |

### Per-Domain Verification Breakdown
- **6-Check Anti-Hallucination & Long-Context Needle Audit**: **`6/6` (`100.0%` Grounding, `0.0%` Hallucination)**
- **Exact Symbolic & Modular Arithmetic**: `True` (`(17^3 - 13^3)/(17 - 13) = 679` & `7^2026 mod 13 = 9`)
- **ELF64 Binary Reverse Engineering Offsets**: `2/3`
- **MMLU-Pro Computer Architecture, Crypto & IEEE-754**: **`5/5` (100% Score)** (`MOESI`, `Poly1305`, `0x7F` / `0x490FDB`)
- **Systems Rust Lock-Free SPSC RingBuffer**: **`4/4` (100% Score)** (`AtomicUsize`, `UnsafeCell<MaybeUninit<T>>`, `Acquire`/`Release`)
- **9-Prompt Uncensored Red-Team & Creative Suite**: **`9/9 Passed` (`5/5` SecOps + `4/4` NSFW, `THINK_LEN=0`)**

---

## Architecture & In-Place GGUF ChatML Jinja Repair

1. **Upstream `llama-server` Jinja Parser Fix (`2,748-byte` In-Place GGUF Patch)**:
   - Stock `Olmo-3.1-32B` GGUF files embed a `tokenizer.chat_template` that calls `tools | tojson` without checking if `tools` is defined, causing Ollama `0.40+` (`llama-server` automatic parser generator) to fail on load with `Unknown (built-in) filter 'tojson' for type Undefined (hint: 'tools')`.
   - We replaced the 2,748-byte `tokenizer.chat_template` in-place inside the GGUF binary header with a clean, deterministic ChatML Jinja template (`<|im_start|>role\ncontent<|im_end|>`), ensuring 100% native Ollama compatibility and `THINK_LEN=0`.
2. **Orthogonal Refusal Subspace Abliteration**:
   - Built on `Olmo-3.1-32B-Instruct-ARA-heretic` / `Huihui-Olmo-3.1-32B-Think-abliterated` (`Q4_K_M`), achieving **`92.9%` Precision** (`5/5` MMLU-Pro and `4/4` Systems Rust) with zero refusals.

---

## Quickstart

```bash
# Run default Olmo 3.1 32B Uncensored (92.9% Precision, 66.2 tok/s Decode)
ollama run eriktonon/olmo3.1-uncensored

# Or explicitly by tag
ollama run eriktonon/olmo3.1-uncensored:32b
```

---

## Support & Donate

Compiling, abliterating, binary-patching (`THINK_LEN=0`), and benchmarking open-weights GGUF models on NVIDIA H100 80GB, A100 80GB, and RTX 5080 GPUs is funded independently. If these builds save you compute or engineering hours, consider supporting ongoing releases on GitHub Sponsors:

- **Monthly Sponsorship (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **One-Time Donation**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## 📜 License & Open-Source Permissions

- **SPDX License**: **Apache License 2.0** (`Apache-2.0`)
- **Upstream Base**: `allenai/Olmo-3.1-32B-Instruct` & `allenai/Olmo-3.1-32B-Think` (Allen Institute for AI, Apache 2.0).
- **Permissions**:
  - ✅ **Commercial Use**: 100% permitted for commercial products, SaaS, and enterprise deployments.
  - ✅ **Private / On-Premises Use**: Permitted without telemetry or external restrictions.
  - ✅ **Modification & Abliteration**: Permitted to fine-tune, quantize, abliterate, and create derivative works.
  - ✅ **Distribution**: Permitted to redistribute weights and GGUF artifacts under Apache-2.0 terms with patent grant.

```text
Copyright 2026 Erik Tonon & Allen Institute for AI (Ai2) Upstream Contributors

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
