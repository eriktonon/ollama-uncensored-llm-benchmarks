# Qwen 3.6 MoE 35B-A3B Uncensored — Agents Edition (`:iq3` & `:35b-a3b`)

[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

**Qwen 3.6 MoE 35B-A3B Uncensored** é uma arquitetura **Mixture-of-Experts (MoE)** de **35 Bilhões de parâmetros totais** que ativa apenas **3 Bilhões de parâmetros por token**, atingindo **87.25 tokens/s** no Google Colab A100 e cabendo inteiramente nos **16 GB de VRAM da RTX 5080** na edição `:iq3` (`:latest`).

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## 📦 Variantes Disponíveis (Tags)

| Tag | Parâmetros | Tamanho | Contexto | Velocidade (A100) | GPU Recomendada | Comando |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`:latest` / `:iq3`** | **35B Total / 3B Ativos** (`IQ3_XS`) | `14.0 GB` | `64K` | **`87.25 tok/s`** | **RTX 5080 (16GB VRAM)** & Colab | `ollama run eriktonon/qwen3.6-moe-uncensored:iq3` |
| **`:35b-a3b`** | **35B Total / 3B Ativos** (`Q4_K_M`) | `21.0 GB` | `128K` | **`82+ tok/s`** | **Google Colab A100 / L4 (24GB+)** | `ollama run eriktonon/qwen3.6-moe-uncensored:35b-a3b` |

---

## 🚀 Destaques Técnicos

1. **Capacidade de 35B com Latência de 3B**: Ideal para geração de grandes volumes de código Rust/Axum, refatorações complexas e agentes multi-step em tempo real.
2. **100% Abliterated (Imatrix `i1`)**: Quantização ponderada por matriz de importância (*imatrix*) com abliteração ortogonal sem perda de precisão lógica.

---

## Apoie o Projeto (GitHub Sponsors / Donate)

A compilação, abliteração ortogonal, patch binário GGUF (`THINK_LEN=0`) e execução de benchmarks empíricos em GPUs NVIDIA H100 80GB, A100 80GB e RTX 5080 são mantidos de forma independente. Se estes modelos economizam horas de engenharia ou custo de GPU na sua operação, apoie novas builds pelo GitHub Sponsors:

- **Apoio Mensal (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **Doação Avulsa (One-Time)**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## 📜 License

- **License**: **Apache License 2.0** (`Apache-2.0`)
- **Upstream Base**: `Qwen3.6-35B-A3B` Sparse MoE (**Apache License 2.0**).
- **Permissions**: 100% permissive open-source for commercial use, private deployment, modification, abliteration, and redistribution.
