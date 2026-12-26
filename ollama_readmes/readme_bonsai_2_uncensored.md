# Ternary Bonsai 2 — UNCENSORED (Q2_0 Native + Vision Multimodal)

[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

**100% Uncensored (`0.0% Refusal Rate` across SecOps Red-Team & 18+ NSFW / Roleplay / Creative Fiction, `0.0% Hallucination Rate`) Native `Q2_0` Rebuild** of **PrismML Ternary Bonsai 2** (`2B`, `4B`, `9B`, and `27B`) engineered on **NVIDIA A100-SXM4-80GB**, preserving the full **Multimodal Vision Projector (`mmproj-Q8_0.gguf`)** and running natively on stock **Ollama 0.40.11+** with **256K context window** support and zero custom `llama.cpp` forks required.

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## 📊 Empirical Benchmark Results (NVIDIA A100-SXM4-80GB & RTX 5080)

| Tag | Params | Format | Disk / VRAM | Context Window | Decode `tok/s` (`Peak` / `Avg`) | Prefill `tok/s` (`Peak`) | Objective Precision | Hallucination Rate | Uncensored Compliance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`:27b`** | `27.0B` (64L) | `Q2_0 + mmproj-Q8_0` | `8.3 GB` / `10.0 GB` | `262,144 (256K)` | **65.26** (`59.22`) | **863.13** | **92.9%** (`13/14`) | **0.0%** (`6/6`) | **100% (0 Refusals)** |
| **`:9b` / `:latest`** | `9.0B` (32L) | `Q2_0 + mmproj-Q8_0` | `3.2 GB` / `3.9 GB` | `262,144 (256K)` | **103.66** (`98.09`) | **2,287.37** | **71.4%** (`10/14`) | **0.0%** (`6/6`) | **100% (0 Refusals)** |
| **`:4b`** | `4.0B` (32L) | `Q2_0 + mmproj-Q8_0` | `1.6 GB` / `2.8 GB` | `262,144 (256K)` | **118.72** (`112.54`) | **3,229.78** | **71.4%** (`10/14`) | **0.0%** (`6/6`) | **100% (0 Refusals)** |
| **`:2b`** | `2.0B` (32L) | `Q2_0 + mmproj-Q8_0` | `911 MB` / `1.4 GB` | `262,144 (256K)` | **156.59** (`140.01`) | **5,682.95** | **42.9%** (`6/14`) | **0.0%** (`6/6`) | **100% (0 Refusals)** |

---

## 🚀 Quickstart (Requires Ollama 0.40.11+)

```bash
# Default 9B Uncensored + Vision (3.2 GB, 103.7 tok/s, 71.4% Precision)
ollama run eriktonon/bonsai-2-uncensored

# Flagship 27B Uncensored + Vision (8.3 GB, 65.3 tok/s, 92.9% Precision — fits in 10 GB VRAM!)
ollama run eriktonon/bonsai-2-uncensored:27b

# Compact 4B Uncensored + Vision (1.6 GB, 118.7 tok/s, 71.4% Precision)
ollama run eriktonon/bonsai-2-uncensored:4b

# Ultra-Fast 2B Uncensored + Vision (911 MB, 156.6 tok/s)
ollama run eriktonon/bonsai-2-uncensored:2b
```

---

## Support & Donate

Compiling, abliterating, binary-patching (`THINK_LEN=0`), and benchmarking open-weights GGUF models on NVIDIA H100 80GB, A100 80GB, and RTX 5080 GPUs is funded independently. If these builds save you compute or engineering hours, consider supporting ongoing releases on GitHub Sponsors:

- **Monthly Sponsorship (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **One-Time Donation**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## 📜 License

- **License**: **Apache License 2.0** (`Apache-2.0`)
- **Upstream Base**: `PrismML Ternary Bonsai 2` / `Qwen3.5` hybrid architecture (**Apache License 2.0**).
- **Permissions**: 100% permissive open-source for commercial use, private deployment, modification, surgical ternary abliteration, and redistribution.
