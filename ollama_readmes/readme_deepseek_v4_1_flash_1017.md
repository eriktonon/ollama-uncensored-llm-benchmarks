# DeepSeek-V4.1-Flash-1017 Uncensored — Agents Edition (`9B Compact` & `27B Large`)

[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

**DeepSeek-V4.1-Flash-1017 Uncensored** é o motor de inteligência técnica **100% Irrestrito (Orthogonally Abliterated + SecOps)** da família DeepSeek-V4.1-Flash, customizado e publicado por **Erik Tonon** para o ecossistema **Agents** e **J.A.R.V.I.S. Sovereign AI**.

> **Status do Modelo**: `UNCENSORED / ABLITERATED` — Vetores de recusa sintética removidos por projeção ortogonal de ativações residuais (*Huihui Abliteration*), mantendo raciocínio técnico profundo, engenharia reversa, auditoria SecOps/OWASP e arquitetura de sistemas sem falsos positivos.

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## 📦 Variantes Disponíveis (Tags)

| Tag | Parâmetros | Tamanho | Contexto | GPU Alvo Recomendada | Comando |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`:latest` / `:9b`** | **9.2B** (Abliterated) | `5.6 GB` | `64K` | GPUs de **8 GB a 16 GB VRAM** (RTX 5080 / Colab T4) | `ollama run eriktonon/deepseek-v4.1-flash-1017:9b` |
| **`:27b`** | **27.0B** (Abliterated) | `16.0 GB` | `128K` | **Google Colab A100 (80GB) / L4 (24GB)** | `ollama run eriktonon/deepseek-v4.1-flash-1017:27b` |

---

## 🚀 Principais Capacidades

1. **100% Uncensored / Abliterated (`Zero Refusal`)**:
   - Responde diretamente a solicitações avançadas de **SecOps**, **Pentest (Strix / OWASP Top 10)**, **Engenharia Reversa de Binários (ELF/PE/Mach-O)**, **Auditoria de Kernel/Firewall** e **Arquitetura de Sistemas Críticos** sem recusas morais artificiais.
2. **Clean Architecture & Engenharia de Software Sênior**:
   - Otimizado para geração de código completo (*Zero Stubs*) em **Rust Nativo** (`Axum 0.7`, `Tokio`, `SQLx`, `PostgreSQL + PostGIS`), **Go**, **Python** e **React 18 / Next.js / TypeScript**.
3. **Execução Agêntica & Tool Calling Nativo**:
   - Template ChatML estruturado para invocação determinística de ferramentas via tags `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` e blocos de raciocínio `<think>...</think>`.

---

## 💻 Como Executar

```bash
# Edição Compacta 9B Uncensored (5.6 GB)
ollama run eriktonon/deepseek-v4.1-flash-1017:latest

# Edição 27B Large Uncensored 128K (16.0 GB)
ollama run eriktonon/deepseek-v4.1-flash-1017:27b
```

---

## Apoie o Projeto (GitHub Sponsors / Donate)

A compilação, abliteração ortogonal, patch binário GGUF (`THINK_LEN=0`) e execução de benchmarks empíricos em GPUs NVIDIA H100 80GB, A100 80GB e RTX 5080 são mantidos de forma independente. Se estes modelos economizam horas de engenharia ou custo de GPU na sua operação, apoie novas builds pelo GitHub Sponsors:

- **Apoio Mensal (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **Doação Avulsa (One-Time)**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## 📜 License

- **License**: **MIT License + Apache License 2.0** (`MIT` / `Apache-2.0`)
- **Upstream Base**: `deepseek-ai/DeepSeek-V4.1-Flash` (**MIT License**) distilled/merged onto `Qwen3.5-9B` & `Qwen3.6-27B` (**Apache License 2.0**).
- **Permissions**: 100% permissive open-source for commercial use, private deployment, modification, abliteration, and redistribution.
