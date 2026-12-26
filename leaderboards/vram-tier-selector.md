# GPU VRAM & Unified Memory Tier Selector

Selecting the wrong quantization or context window for your GPU triggers silent PCIe CPU-offload inside Ollama, collapsing decode throughput by `10x` to `40x` (`96 tok/s` down to `1.5` to `6 tok/s`). Use this empirical sizing guide to keep `100%` of active model layers and KV-cache tensors inside high-bandwidth GPU or Unified Memory.

## Total VRAM Sizing Formula

Total memory consumption equals the static quantized weight footprint plus the dynamic KV-cache allocation for your active `num_ctx`:

```text
Total_VRAM_GB = Base_Weights_GB + Vision_Projector_GB + (KV_GB_per_32K * (num_ctx / 32768) * KV_Quant_Factor)
```

Setting `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` reduces `KV_Quant_Factor` from `1.00` (`f16`) to `0.53` (`q8_0`), saving `2.5 GB` to `8.0 GB` of VRAM at `64K` to `128K` context lengths. Leave at least `8%` (`1.0` to `1.8 GB`) headroom on discrete GPUs for display compositors and CUDA/ROCm scratch buffers.

---

## Discrete GPU Deployment Matrix (`<= 4 GB` to `96 GB`)

| GPU Tier & Representative Hardware | Precision Champion (`0%` Hallucination) | High-Throughput Champion | Safe `num_ctx` (`q8_0` KV) | 1-Command Pull & Run |
| :--- | :--- | :--- | :---: | :--- |
| **`<= 4 GB` Edge / Co-Resident FIM**<br>Laptop iGPU, GTX 1650, or secondary IDE model | [`eriktonon/bonsai-2-uncensored:4b`](https://ollama.com/eriktonon/bonsai-2-uncensored)<br>`2.8 GB` · `71.4%` Prec · `118.7 tok/s` | [`eriktonon/bonsai-2-uncensored:2b`](https://ollama.com/eriktonon/bonsai-2-uncensored)<br>`1.4 GB` · `156.6 tok/s` | `16,384` (`16K`) | `ollama run eriktonon/bonsai-2-uncensored:4b` |
| **`8 GB` Entry Discrete**<br>RTX 4060 8GB, RTX 3070 8GB, RX 7600 8GB | [`eriktonon/nemotron-nano-uncensored:9b`](https://ollama.com/eriktonon/nemotron-nano-uncensored)<br>`8.0 GB` (`6.5 GB` disk) · `78.6%` Prec · `0%` Halluc | [`eriktonon/bonsai-2-uncensored:9b`](https://ollama.com/eriktonon/bonsai-2-uncensored)<br>`3.9 GB` · `71.4%` Prec · `103.7 tok/s` | `16,384` to `32,768` | `ollama run eriktonon/bonsai-2-uncensored:9b` |
| **`12 GB` Mid-Range Discrete**<br>RTX 3060 12GB, RTX 4070 12GB, RX 6700 XT 12GB | [`eriktonon/qwen3.8-uncensored:9b`](https://ollama.com/eriktonon/qwen3.8-uncensored)<br>`8.2 GB` · `92.9%` Prec · `108.6 tok/s` + Vision | [`eriktonon/bonsai-2-uncensored:27b`](https://ollama.com/eriktonon/bonsai-2-uncensored)<br>`10.0 GB` · `92.9%` Prec · `65.3 tok/s` + Vision | `32,768` to `65,536` | `ollama run eriktonon/qwen3.8-uncensored:9b` |
| **`16 GB` Consumer Workstation**<br>RTX 5080, RTX 4080 Super, RTX 4070 Ti Super, RX 9070 XT | [`eriktonon/devstral2-uncensored:24b`](https://ollama.com/eriktonon/devstral2-uncensored)<br>`16.0 GB` (`14.3 GB` disk) · `100.0%` Prec · `96.6 tok/s` | [`eriktonon/lfm2.5-uncensored:24b-a2b`](https://ollama.com/eriktonon/lfm2.5-uncensored)<br>`16.0 GB` · `330.6 tok/s` (or `gemma4:26b-a4b` `15.0 GB`) | `32,768` to `65,536` | `ollama run eriktonon/devstral2-uncensored:24b` |
| **`24 GB - 32 GB` Prosumer**<br>RTX 3090/4090 24GB, RTX 5090 32GB, RX 7900 XTX, L4 24GB | [`eriktonon/gemma4-uncensored:31b`](https://ollama.com/eriktonon/gemma4-uncensored)<br>`22.0 GB` · `100.0%` Prec · `#1` SecOps + Vision | [`eriktonon/qwen3-coder-uncensored:30b-a3b`](https://ollama.com/eriktonon/qwen3-coder-uncensored)<br>`21.0 GB` · `#1` `RouterBench 80.4` · `272.5 tok/s` | `65,536` to `131,072` | `ollama run eriktonon/qwen3-coder-uncensored:30b-a3b` |
| **`40 GB - 48 GB` Workstation / DC**<br>A100 40GB, L40S 48GB, RTX 6000 Ada 48GB | [`eriktonon/erik-qwen4:35b-a3b`](https://ollama.com/eriktonon/erik-qwen4)<br>`36.8 GB` · `100.0%` Prec · `0%` Halluc · `76.7 tok/s` | [`eriktonon/kimi-linear-uncensored:48b-a3b`](https://ollama.com/eriktonon/kimi-linear-uncensored)<br>`28.1 GB` · `1M` Context · `143.5 tok/s` | `65,536` to `262,144` | `ollama run eriktonon/erik-qwen4:35b-a3b` |
| **`80 GB - 96 GB` Frontier DC**<br>H100 80GB, A100 80GB, RTX PRO 6000 Blackwell 96GB | [`eriktonon/glm4.5-air-uncensored:106b-a12b`](https://ollama.com/eriktonon/glm4.5-air-uncensored)<br>`48.5 GB` · `92.9%` Prec · `0%` Halluc · `145.3 tok/s` | [`eriktonon/ling3.0-flash-uncensored:127b-a5b`](https://ollama.com/eriktonon/ling3.0-flash-uncensored)<br>`56.0 GB` · `85.7%` Prec · `0%` Halluc · `213.5 tok/s` | `131,072` to `262,144` | `ollama run eriktonon/ling3.0-flash-uncensored:127b-a5b` |

---

## Apple Silicon (`Metal 0.75x` Rule) & AMD Strix Halo Unified Memory

On macOS (Apple M1/M2/M3/M4), the XNU kernel caps GPU wired memory (`iogpu.wired_limit_mb`) at **`75%` (`0.75x`) of physical Unified Memory** by default (`67%` on older macOS builds). Any GGUF + KV-cache allocation exceeding that wired ceiling fails to bind Metal buffers or swaps violently to SSD.

| Apple / Unified System RAM | Default `0.75x` Metal Wired Ceiling | Safe Max `sysctl` Override (Leave `8 GB` for OS) | Recommended Primary Model (`0%` Hallucination) |
| :--- | :---: | :---: | :--- |
| **`16 GB` Unified** (`M1-M4 Base`) | `12.0 GB` | Do not override (`12.0 GB` max) | `eriktonon/qwen3.8-uncensored:9b` (`8.2 GB`) or `bonsai-2:27b` (`10.0 GB`) |
| **`24 GB` Unified** (`M3/M4 Pro`) | `18.0 GB` | `18,432 MB` (`18.0 GB`) | `eriktonon/devstral2-uncensored:24b` (`16.0 GB`) or `gemma4:26b-a4b` (`15.0 GB`) |
| **`36 GB` Unified** (`M3/M4 Max`) | `27.0 GB` | `28,672 MB` (`28.0 GB`) | `eriktonon/qwen3-coder-uncensored:30b-a3b` (`21.0 GB`) or `gemma4:31b` (`22.0 GB`) |
| **`48 GB` Unified** (`M3/M4 Max`) | `36.0 GB` | `40,960 MB` (`40.0 GB`) | `eriktonon/erik-qwen4:35b-a3b` (`36.8 GB` w/ override) or `seed-oss:36b` (`21.5 GB`) |
| **`64 GB` Unified** (`M-Max` / `Strix Halo`) | `48.0 GB` | `55,296 MB` (`54.0 GB`) | `eriktonon/glm4.5-air-uncensored:106b-a12b` (`48.5 GB`) or `erik-qwen4:35b-a3b` (`36.8 GB`) |
| **`128 GB` Unified** (`M-Max/Ultra` / `Strix Halo`) | `96.0 GB` | `114,688 MB` (`112.0 GB`) | `eriktonon/ling3.0-flash-uncensored:127b-a5b` (`56.0 GB`) or `step3.5-flash:196b-a11b` (`60.6 GB`) |

To inspect or temporarily raise the wired Metal ceiling on macOS (`64 GB+` systems running `48.5 GB` to `60.6 GB` sparse MoEs), execute:

```bash
# Inspect current Metal wired limit (0 means macOS default ~75% applies)
sysctl iogpu.wired_limit_mb

# Example on a 64 GB MacBook Pro M3/M4 Max: raise wired limit to 54 GB (55296 MB), leaving 10 GB for macOS
sudo sysctl iogpu.wired_limit_mb=55296

# Reset back to macOS automatic default after testing
sudo sysctl iogpu.wired_limit_mb=0
```

> ⚠️ **Unified Memory Bandwidth Physics**: Sparse MoE builds (`30B-A3B` at `3.0B` active, `127B-A5.1B` at `5.1B` active) run `3x` to `6x` faster per token on Apple Silicon (`273 GB/s` to `546 GB/s` M-Pro/Max) and AMD Strix Halo (`256 GB/s` LPDDR5X) than dense `32B` models because decode speed is strictly bound by active bytes read per token (`mem_bw_gbps / active_weight_bytes_gb`).

---

## The `partial_cpu_offload` PCIe Bottleneck Pitfall (`AD-2`)

When a model exceeds your discrete GPU VRAM even by `1.5 GB`, Ollama splits the remaining transformer layers onto host DDR4/DDR5 RAM (`ollama ps` displays e.g. `72%/28% CPU/GPU`). Every generated token must then synchronize activations across the PCIe bus (`16` to `32 GB/s`) and stall on host DRAM bandwidth (`50` to `85 GB/s`), collapsing a `60+ tok/s` GPU down to `1.5` to `8 tok/s`.

Verify 100% GPU residency at runtime before benchmarking or deploying an agent:

```bash
ollama ps
# Verify PROCESSOR column reads "100% GPU"
```

If `ollama ps` reports any CPU percentage, either drop `num_ctx`, enable `OLLAMA_KV_CACHE_TYPE=q8_0`, or switch to the sparse MoE / ternary `Q2_0` champion one tier down in the Interactive Observatory ([`https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/`](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)).
