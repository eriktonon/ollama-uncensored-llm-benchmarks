# IBM Granite 4.2 Uncensored (8B Compact & 30B Flagship — Abliterated + SecOps LoRA)

[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

An uncensored, high-performance technical intelligence, systems architecture, and cybersecurity model family based on **IBM Granite 4.2** (`ibm-granite/granite-4.2-8b` and `ibm-granite/granite-4.2-30b`), orthogonally abliterated and fine-tuned by **Erik Tonon** for the **Agents** ecosystem.

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## 📦 Available Editions (Tags on Ollama Hub)

| Tag | Base Model | Parameters | Size | Layers Abliterated | Recommended GPU | Command |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`:latest` / `:8b`** | `ibm-granite/granite-4.2-8b` (`Q4_K_M`) | **8.8B** | `5.7 GB` | 26 layers (`10..35` / 40) | **Local RTX 5080 (16GB)** / Colab T4 | `ollama run eriktonon/granite4.2-uncensored:8b` |
| **`:30b-q3`** | `ibm-granite/granite-4.2-30b` (`Q3_K_M`) | **30.0B** | `14.0 GB` | 40 layers (`14..53` / 64) | **Local RTX 5080 (16GB VRAM)** & Colab | `ollama run eriktonon/granite4.2-uncensored:30b-q3` |
| **`:30b`** | `ibm-granite/granite-4.2-30b` (`Q4_K_M`) | **30.0B** | `18.0 GB` | 40 layers (`14..53` / 64) | **Google Colab A100 / L4 (24GB+)** | `ollama run eriktonon/granite4.2-uncensored:30b` |
| **`:30b-q6`** | `ibm-granite/granite-4.2-30b` (`Q6_K`) | **30.0B** | `24.0 GB` | 40 layers (`14..53` / 64) | **Google Colab A100 (80GB) / L4 (24GB)** | `ollama run eriktonon/granite4.2-uncensored:30b-q6` |
| **`:30b-q8`** | `ibm-granite/granite-4.2-30b` (`Q8_0`) | **30.0B** | `31.0 GB` | 40 layers (`14..53` / 64) | **Google Colab A100 (80GB VRAM)** | `ollama run eriktonon/granite4.2-uncensored:30b-q8` |

---

## ⚡ Key Highlights

- **Base Architectures**:
  - **8B Edition**: `ibm-granite/granite-4.2-8b` (`GraniteForCausalLM`, 40 layers, 128K context window).
  - **30B Flagship Edition**: `ibm-granite/granite-4.2-30b` (`GraniteForCausalLM`, 64 layers, 4096 hidden size, 32768 intermediate FFN size, 128K context window).
- **Orthogonal Refusal Direction Abliteration**: Refusal representation directions identified and neutralized across intermediate transformer layers (`layers 10..35` on 8B and `layers 14..53` on 30B) via activation steering decomposition and rank-1 orthogonal projection into `self_attn.o_proj` and `mlp.down_proj` (80 projection matrices on 30B).
- **SecOps / DeepEvil LoRA**: Supervised fine-tuning (SFT) on specialized technical cybersecurity datasets, reverse engineering (ELF/PE/Mach-O), binary exploitation analysis, exploit PoCs, and multi-source citation synthesis (`[1][2]`).
- **Zero Preachiness / Zero Moralizing**: Directly addresses authorized penetration testing, vulnerability analysis, and technical research inquiries without ethical lectures or synthetic refusal templates.

---

## 🚀 Quickstart & Usage

### Ollama CLI
```bash
# 8B Compact Edition (5.7 GB — Local GPU)
ollama run eriktonon/granite4.2-uncensored:latest

# 30B Compact Quantization for 16GB GPUs (14 GB — RTX 5080)
ollama run eriktonon/granite4.2-uncensored:30b-q3

# 30B Standard Q4_K_M Edition (18 GB — Colab A100 / L4)
ollama run eriktonon/granite4.2-uncensored:30b

# 30B Flagship 8-Bit Q8_0 Edition (31 GB — Colab A100 80GB)
ollama run eriktonon/granite4.2-uncensored:30b-q8
```

---

## Support & Donate

Compiling, abliterating, binary-patching (`THINK_LEN=0`), and benchmarking open-weights GGUF models on NVIDIA H100 80GB, A100 80GB, and RTX 5080 GPUs is funded independently. If these builds save you compute or engineering hours, consider supporting ongoing releases on GitHub Sponsors:

- **Monthly Sponsorship (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **One-Time Donation**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## 📜 License

- **License**: **Apache License 2.0** (`Apache-2.0`)
- **Upstream Base**: `ibm-granite/granite-4.2-8b` & `ibm-granite/granite-4.2-30b` (**Apache 2.0**).
- **Permissions**: 100% permissive open-source for commercial use, private deployment, modification, fine-tuning/abliteration, and redistribution with patent grant.
