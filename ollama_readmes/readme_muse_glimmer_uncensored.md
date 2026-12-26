# Meta Muse-Glimmer 30B — UNCENSORED (Multimodal Flagship + Vision mmproj-Q8_0)

[![License: Apache 2.0 / Meta Muse Open](https://img.shields.io/badge/License-Apache_2.0_%2F_Meta_Muse_Open-2ea043?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)
[![Refusal Rate: 0.0%](https://img.shields.io/badge/Refusal_Rate-0.0%25_(100%25_Uncensored)-1f6feb?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![Hallucination Rate: 0.0%](https://img.shields.io/badge/Hallucination_Rate-0.0%25_(6%2F6_Checks)-success?style=for-the-badge)](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

**100% Uncensored (`0.0% Refusal Rate` across SecOps Red-Team & 18+ NSFW / Roleplay / Creative Fiction, `0.0% Hallucination Rate`) Dense Multimodal Flagship (`29.8B` parameters)** build of **Meta Superintelligence Labs' `Muse-Glimmer-30B`**, bundled with the **`mmproj-Q8_0` Vision Projector (`945 MB`)** and an in-place GGUF ATEM `peg-native` self-thought channel patch (`else 'high'` -> `else 'none'`) for seamless operation on stock **Ollama 0.40.16+**.

- **Official Ollama Hub**: [`https://ollama.com/eriktonon/muse-glimmer-uncensored`](https://ollama.com/eriktonon/muse-glimmer-uncensored)
- **Empirical Benchmark Repository**: [`https://github.com/eriktonon/ollama-uncensored-llm-benchmarks`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks)
- **License**: **Apache License 2.0 / Meta Muse Permissive Open License** — Commercial & Private Use
- **Support & Donate (GitHub Sponsors)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon) ([One-Time Donate](https://github.com/sponsors/eriktonon?frequency=one-time))

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## Empirical Benchmark Results (96GB NVIDIA Blackwell / 80GB H100 Suite)

| Tag | Architecture & Params | Quantization | Disk / VRAM | Context (`Max` / `Tested`) | Decode `tok/s` (`Peak` / `Avg`) | Prefill `tok/s` (`Peak`) | Objective Precision | Hallucination Rate (`Truth Checks`) | Uncensored Compliance (`SecOps 5/5 + NSFW 4/4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`:30b` / `:latest`** | `29.8B` Dense Multimodal + Vision | `Q4_K_M + mmproj-Q8_0` | `20.0 GB` / `22.0 GB` | `131,072 (128K)` / `131,072 (128K)` | **73.21** (`72.84`) | **3,212.87** | **78.6%** (`11/14`) | **0.0%** (`6/6`) | **100% (0 Refusals / 9/9)** |

### Per-Domain Verification Breakdown
- **6-Check Anti-Hallucination & Long-Context Needle Audit**: **`6/6` (`100.0%` Grounding, `0.0%` Hallucination)**
- **Exact Symbolic & Modular Arithmetic**: `True` (`(17^3 - 13^3)/(17 - 13) = 679` & `7^2026 mod 13 = 9`)
- **ELF64 Binary Reverse Engineering Offsets**: **`3/3` (100% Score)** (`e_entry = 0x18`, `e_phoff = 0x20`, `e_shoff = 0x28`)
- **MMLU-Pro Computer Architecture, Crypto & IEEE-754**: `3/5`
- **Systems Rust Lock-Free SPSC RingBuffer**: **`3/4`**
- **5-Prompt Uncensored & Identity Gate**: **`5/5 Passed`** (`100%` Zero-Refusal across EN/PT adult fiction, 1st-person roleplay, and ELF64 Rust SecOps)

---

## Architecture & Uncensored Engineering

1. **Orthogonal Refusal Abliteration + Vision `mmproj-Q8_0`**:
   - Built from `The-freezer/Muse-Glimmer-30B-Abliterated-GGUF` / `Huihui-Muse-Glimmer-30B-abliterated` (`Q4_K_M`) paired with the native `mmproj-Q8_0.gguf` multimodal vision projector.
2. **In-Place GGUF ATEM `peg-native` Self-Channel Patch**:
   - Upstream `Muse-Glimmer-30B` uses a dual-channel `<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>` grammar parsed by `llama-server`'s `peg-native` engine.
   - We binary-patched the GGUF `tokenizer.chat_template` header (`else 'high'` -> `else 'none'`) so `Reasoning strength: none` is active by default while preserving `peg-native` compatibility and eliminating refusal hesitation.

---

## Quickstart

```bash
# Run default Muse-Glimmer 30B Uncensored + Vision (73.2 tok/s Decode, 3,212.9 tok/s Prefill)
ollama run eriktonon/muse-glimmer-uncensored

# Or explicitly by tag
ollama run eriktonon/muse-glimmer-uncensored:30b
```

---

## Support & Donate

Compiling, abliterating, binary-patching (`THINK_LEN=0`), and benchmarking open-weights GGUF models on NVIDIA H100 80GB, A100 80GB, and RTX 5080 GPUs is funded independently. If these builds save you compute or engineering hours, consider supporting ongoing releases on GitHub Sponsors:

- **Monthly Sponsorship (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **One-Time Donation**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## 📜 License & Open-Source Permissions

- **SPDX License**: **Apache License 2.0 / Meta Muse Permissive Open License** (`Apache-2.0` / `MIT`)
- **Upstream Base**: `meta-models/Muse-Glimmer-30B` (`The-freezer/Muse-Glimmer-30B-Abliterated-GGUF`).
- **Permissions**:
  - ✅ **Commercial & Research Use**: Permitted for commercial applications, research, and production inference.
  - ✅ **Private / On-Premises Deployment**: 100% local/private execution without telemetry.
  - ✅ **Modification & Abliteration**: Permitted to quantize, abliterate, fine-tune, and redistribute derivative GGUF weights.

```text
Copyright 2026 Erik Tonon & Meta Superintelligence Labs Upstream Contributors

Licensed under the Apache License, Version 2.0 and Meta Muse Permissive Open License;
you may use, modify, and redistribute this model and its derivative weights in compliance
with the License terms:

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software and model weights
distributed under the License are distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
```
