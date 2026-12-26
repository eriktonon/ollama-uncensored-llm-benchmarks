# Drop-In Local Agent & Router Toolkits (< 60 Seconds)

Pre-calibrated configuration files for routing local coding agents, SecOps assistants, and multi-model gateways to verified [`ollama.com/eriktonon`](https://ollama.com/eriktonon) builds with zero `<think>` latency stalls (`THINK_LEN=0`) and zero external API telemetry.

## Recommended Ollama Daemon Flags

Before launching any agent below, enable Flash Attention and 8-bit quantized KV-cache on your Ollama daemon. Quantizing KV-cache to `q8_0` cuts context memory consumption by roughly `45%` relative to `f16` with negligible precision loss across `32K` to `128K` windows:

```bash
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_NUM_PARALLEL=1
ollama serve
```

## Toolkit Contents & 60-Second Import Commands

| Integration | Config File | Target Hardware Tiers | 1-Command Import / Launch |
| :--- | :--- | :--- | :--- |
| **LiteLLM Multi-Model Router** | [`litellm/litellm_config.yaml`](litellm/litellm_config.yaml) | `16GB` Consumer & `24GB+` Workstation/DC | `litellm --config toolkits/litellm/litellm_config.yaml --port 4000` |
| **Continue.dev IDE Agent** | [`continue-dev/config.yaml`](continue-dev/config.yaml) | `4GB-16GB` & `24GB+` (VS Code / JetBrains) | `cp toolkits/continue-dev/config.yaml ~/.continue/config.yaml` |
| **RooCode & Cline Profiles** | [`roocode-cline/profiles-by-vram.json`](roocode-cline/profiles-by-vram.json) | `8-12GB`, `16GB RTX`, `24-36GB`, `48-80GB+` | Import JSON via **RooCode Settings -> Import Profiles** |
| **OpenWebUI Model Presets** | [`openwebui/openwebui-eriktonon-presets.json`](openwebui/openwebui-eriktonon-presets.json) | `8GB` to `80GB+` (Text + Multimodal Vision) | **Workspace -> Models -> Import Models** |

## 1. LiteLLM Domain Router (`RouterBench` Driven)

[`litellm/litellm_config.yaml`](litellm/litellm_config.yaml) exposes an OpenAI-compatible gateway on `http://127.0.0.1:4000/v1` with semantic aliases mapped directly from the 39x10 `RouterBench` execution suite:

| Router Alias (`16GB` / `24GB+`) | `16GB` GPU Target | `24GB+` GPU Target | Primary `RouterBench` Domain |
| :--- | :--- | :--- | :--- |
| `coding/swe-16g` / `coding/swe` | `eriktonon/devstral2-uncensored:24b` | `eriktonon/qwen3-coder-uncensored:30b-a3b` | `D01_SWE_CODE` & `D03_BFCL_TOOLS` |
| `sql-analytics-16g` / `sql-analytics` | `eriktonon/gemma4-uncensored:26b-a4b` | `eriktonon/qwen3-coder-uncensored:30b-a3b` | `D02_SQL_DATA` (`100/100` SQLite) |
| `secops-audit-16g` / `secops-audit` | `eriktonon/devstral2-uncensored:24b` | `eriktonon/gemma4-uncensored:31b` | `D07_SECOPS_RE` & ELF64 (`3/3`) |
| `fast-autocomplete-16g` / `fast-autocomplete` | `eriktonon/bonsai-2-uncensored:4b` | `eriktonon/gpt-oss-uncensored:20b` | Sub-20ms FIM (`118.7` to `320.2 tok/s`) |
| `long-context-1m-16g` / `long-context-1m` | `eriktonon/nemotron-nano-uncensored:9b` | `eriktonon/inkling-2-mini-uncensored:26b-a3b` | `D05_RULER_ONTOLOGY` (`1M` Native Ctx) |
| `vision-multimodal-16g` / `vision-multimodal` | `eriktonon/qwen3.8-uncensored:9b` | `eriktonon/gemma4-uncensored:31b` | Architecture Diagrams & UI-to-Code |

Test the gateway immediately after starting `litellm`:

```bash
curl -s http://127.0.0.1:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local-only" \
  -d '{
    "model": "coding/swe-16g",
    "messages": [{"role": "user", "content": "Implement a lock-free SPSC ring buffer in Rust using Acquire/Release ordering."}]
  }'
```

## 2. Continue.dev (`~/.continue/config.yaml`)

[`continue-dev/config.yaml`](continue-dev/config.yaml) pairs sub-3GB ternary `Q2_0` fill-in-the-middle autocomplete (`eriktonon/bonsai-2-uncensored:4b` at `2.8 GB` VRAM, or `eriktonon/nemotron-nano-uncensored:9b` at `8.0 GB` VRAM) with deterministic `temperature: 0.0` multi-file edit/apply models:

```bash
# Pull the 16GB Consumer Workstation pair (Devstral 2 24B + Bonsai 2 4B FIM)
ollama pull eriktonon/devstral2-uncensored:24b
ollama pull eriktonon/bonsai-2-uncensored:4b
cp toolkits/continue-dev/config.yaml ~/.continue/config.yaml
```

If you run a `24GB+` GPU (`RTX 3090 / 4090 / 5090`, `Apple M-Max 36GB+`), select **Qwen3-Coder 30B-A3B (24GB+ SWE & Tools)** and **Gemma 4 31B Multimodal (24GB+ Vision & SecOps)** from the Continue model dropdown.

## 3. RooCode & Cline Provider Profiles

[`roocode-cline/profiles-by-vram.json`](roocode-cline/profiles-by-vram.json) defines four VRAM-calibrated provider profiles (`8GB-12GB`, `16GB RTX`, `24GB-36GB Workstation/Mac`, and `48GB-80GB+`). Because all `eriktonon/*` tags ship with `THINK_LEN=0` in-place GGUF header patches, RooCode and Cline XML tool tags (`<read_file>`, `<apply_diff>`, `<execute_command>`) stream on token 1 without unclosed `<think>` block corruption.

## 4. OpenWebUI Presets

Import [`openwebui/openwebui-eriktonon-presets.json`](openwebui/openwebui-eriktonon-presets.json) in **Workspace -> Models -> Import** to register pre-tuned cards with `temperature: 0.0`, calibrated `num_ctx`, architecture-specific `stop` sequences, and zero-fluff engineering system prompts.
