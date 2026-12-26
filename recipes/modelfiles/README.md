# Canonical Ollama Modelfiles & Runtime Tuning

Representative `Modelfile` templates matching the production configurations published under [`ollama.com/eriktonon`](https://ollama.com/eriktonon), alongside daemon-level KV-cache and Flash Attention optimizations.

## Daemon Environment Tuning (`Flash Attention` + `Q8_0` KV-Cache)

Stock Ollama defaults to `f16` KV-cache tensors. At `65,536` (`64K`) or `131,072` (`128K`) context lengths on dense `24B` to `32B` models, `f16` KV-cache consumes `8 GB` to `18 GB` of extra VRAM and pushes `16 GB` and `24 GB` GPUs into PCIe CPU-offload (`1.5` to `8 tok/s`).

Configure these environment variables on your Ollama host (`systemd` unit, Docker Compose, or shell profile):

```bash
# Required for quantized KV-cache and faster long-context prefill
export OLLAMA_FLASH_ATTENTION=1

# Cuts KV-cache VRAM footprint by ~45% vs f16 with near-zero perplexity impact
export OLLAMA_KV_CACHE_TYPE=q8_0

# Prevent multi-request KV allocation from multiplying context VRAM by 4x
export OLLAMA_NUM_PARALLEL=1
```

| `OLLAMA_KV_CACHE_TYPE` | Relative KV Memory | Precision Impact (`Suite A` & `Suite B` Needle) | Recommended Use Case |
| :--- | :---: | :--- | :--- |
| `f16` (Ollama default) | `100%` (`1.00x`) | Baseline reference (`0.0%` delta) | Datacenter `40GB-96GB` GPUs or `<= 16K` context |
| `q8_0` (**Recommended**) | `~53%` (`0.53x`) | Indistinguishable on `6/6` Needle & ELF64 checks | `32K-128K` context on `8GB`, `16GB`, and `24GB` GPUs |
| `q4_0` (Extreme long-ctx) | `~28%` (`0.28x`) | Minor degradation on exact hex hashes beyond `128K` | Fitting `128K+` context on `8GB-12GB` entry GPUs |

---

## Included Canonical Templates

| Template File | Base Model & VRAM Tier | Purpose & Key Configuration |
| :--- | :--- | :--- |
| [`Modelfile.devstral2-24b`](Modelfile.devstral2-24b) | `eriktonon/devstral2-uncensored:24b` (`16GB`) | `100.0%` Precision SWE & SecOps build tuned to `64K` active context (`temperature 0.0`). |
| [`Modelfile.qwen3.8-9b`](Modelfile.qwen3.8-9b) | `eriktonon/qwen3.8-uncensored:9b` (`8GB-12GB`) | Multimodal Vision (`mmproj-Q8_0`) + pre-closed ChatML `<think></think>` direct output. |
| [`Modelfile.gemma4-31b`](Modelfile.gemma4-31b) | `eriktonon/gemma4-uncensored:31b` (`24GB+`) | Multimodal Vision + `#1` `D07_SECOPS_RE` (`100/100`) with `<\|channel>thought<channel\|>` direct turn template. |
| [`Modelfile.qwen3-coder-30b`](Modelfile.qwen3-coder-30b) | `eriktonon/qwen3-coder-uncensored:30b-a3b` (`24GB+`) | `#1` `RouterBench` (`80.4`, `272.5 tok/s` peak) tuned for `128K` multi-file repositories and JSON tool calls. |
| [`Modelfile.bonsai2-ternary-q2_0`](Modelfile.bonsai2-ternary-q2_0) | `eriktonon/bonsai-2-uncensored:27b` (`10GB`) | Native 2-bit symmetric ternary `Q2_0` (`{-1, 0, +1}`) + Vision `mmproj-Q8_0` (`92.9%` Precision in `10 GB` VRAM). |
| [`Modelfile.ring-flash2-enable-think`](Modelfile.ring-flash2-enable-think) | `eriktonon/ring-flash2-uncensored:103b-a6b` (`48GB+`) | Re-enables `<think>` RL Chain-of-Thought scratchpad on `Ring-Flash-2.0` to restore formal math and code accuracy. |

## Building a Custom Local Tag

Pull the upstream `eriktonon/*` base image (or point `FROM` to a local GGUF patched via `ollama-bench patch-gguf`) and create a deterministic local tag:

```bash
ollama pull eriktonon/devstral2-uncensored:24b
ollama create local/devstral2-swe:24b -f recipes/modelfiles/Modelfile.devstral2-24b
ollama run local/devstral2-swe:24b
```
