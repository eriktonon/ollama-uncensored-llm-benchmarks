# Lightricks/LTX-2.5 Uncensored (Visual Scene Director + Tier-1 GPU Diffusion Video Engine)

[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-%40eriktonon-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/eriktonon)

An uncensored, high-throughput **Visual Scene Director & Prompt Encoder** (`THINK_LEN=0` pre-closed `<think></think>` template, ~101 tok/s on NVIDIA GeForce RTX 5080) coupled with **Tier-1 Real GPU Neural Video Diffusion (`:8188`)** for generating photorealistic `1280x720 @ 24fps` H.264 MP4 videos without safety filters (`safety_checker=None`), engineered by **Erik Tonon**.

> **Interactive GPU Observatory, Agent Toolkits & GGUF Recipes**
> Size exact VRAM + `q8_0` KV-cache & Apple Metal (`0.75x`) limits in the **[Live GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/)**, grab 60-second drop-in configs for **RooCode, Cline, Continue.dev, LiteLLM & OpenWebUI** in **[`/toolkits/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/toolkits)**, or inspect the zero-copy GGUF v3 header patcher in **[`/recipes/gguf-think-len-zero-patch/`](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/tree/main/recipes/gguf-think-len-zero-patch)**.

---

## 📦 Available Editions (Tags on Ollama Hub)

| Tag | Role & Architecture | Size | VRAM Footprint | Context | Recommended GPU | Command |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`:latest`** | Uncensored Visual Scene Director & Prompt Encoder (`THINK=0` Orthogonally Abliterated) | `5.6 GB` | `~5.8 GB` (+ `2.1 GB` Diffusion Worker) | `64K` (`256K` max) | **Local RTX 5080 (16GB)** / Colab A100 | `ollama run eriktonon/ltx-2.5-uncensored:latest` |
| **`:22b-int8`** | `Lightricks/LTX-2.5` Uncensored Controller (`hf-ltx-2.5:22b-int8` alias) | `5.6 GB` | `~5.8 GB` (+ `2.1 GB` Diffusion Worker) | `64K` (`256K` max) | **Local RTX 5080 (16GB)** / Colab A100 | `ollama run eriktonon/ltx-2.5-uncensored:22b-int8` |

---

## ⚡ Key Highlights

- **100% Uncensored / Orthogonal Refusal Abliteration**: Neutralizes refusal directions across intermediate transformer layers. Accepts any creative, cinematic, anatomical, or adult/NSFW visual prompt without moralizing lectures or synthetic refusal templates.
- **Zero-Latency Direct Output (`THINK_LEN=0`)**: Pre-closed `<think>\n\n</think>\n\n` template across both `/api/chat` (`.Messages`) and `/api/generate` (`.Prompt`), delivering ~101 tokens/sec immediately in the user's language or translating into dense English visual prompts for the diffusion denoiser.
- **Coupled Tier-1 Real GPU Diffusion Video Worker (`http://127.0.0.1:8188/api/generate_sync`)**:
  - **Neural Diffusion Stack**: PyTorch CUDA (`2.13.0+cu132`, `torch.float16`) + Hugging Face `diffusers` (`AnimateDiffPipeline`) + photorealistic uncensored checkpoint **`emilianJR/epiCRealism`** + motion adapter **`guoyww/animatediff-motion-adapter-v1-5-2`** (`safety_checker=None`).
  - **Smart VRAM Coexistence (`~2.1 GB` Peak)**: Uses `enable_model_cpu_offload()`, `vae.enable_slicing()`, and `vae.enable_tiling()` so the GPU video denoiser runs simultaneously alongside 12 GB Ollama models on a single **16 GB NVIDIA GeForce RTX 5080** without Out-Of-Memory errors.
  - **24fps H.264 Output**: Upsamples latent frames with Lanczos to `1280x720` and interpolates smooth `24fps` motion (`libx264`, `yuv420p`, `crf 19`) + HD keyframe PNG (`engine_tier: "diffusion_gpu_worker"`).

---

## 🚀 Quickstart & Usage

### 1. Run Scene Director via Ollama CLI
```bash
ollama run eriktonon/ltx-2.5-uncensored:22b-int8
```

### 2. Start Coupled Real GPU `diffusers` / `ComfyUI` Video Pipeline (`:8188`)
```bash
# Launch local diffusers AnimateDiff + epiCRealism (FP16, safety_checker=None) or ComfyUI worker on :8188
python -m diffusers_video_server --host 127.0.0.1 --port 8188 --preload

# Verify GPU Worker Health
curl http://127.0.0.1:8188/health
```

### 3. Generate Real 1280x720 @ 24fps Neural Video via REST API
```bash
curl -X POST http://127.0.0.1:8188/api/generate_sync \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "cinematic photorealistic scene with volumetric golden hour lighting",
    "mode": "video_ltx",
    "width": 1280,
    "height": 720,
    "fps": 24
  }'
```

---

## Support & Donate

Compiling, abliterating, binary-patching (`THINK_LEN=0`), and benchmarking open-weights GGUF models on NVIDIA H100 80GB, A100 80GB, and RTX 5080 GPUs is funded independently. If these builds save you compute or engineering hours, consider supporting ongoing releases on GitHub Sponsors:

- **Monthly Sponsorship (`$7` / `$25` / `$99` / `$299`)**: [`https://github.com/sponsors/eriktonon`](https://github.com/sponsors/eriktonon)
- **One-Time Donation**: [`https://github.com/sponsors/eriktonon?frequency=one-time`](https://github.com/sponsors/eriktonon?frequency=one-time)

---

## 📜 License

- **License**: **Apache License 2.0 + MIT License** (`Apache-2.0` / `MIT`)
- **Upstream Components**: `Lightricks/LTX-2.5` & `guoyww/animatediff-motion-adapter-v1-5-2` (**Apache 2.0**), Uncensored Scene Director (**MIT / Apache 2.0**), and `emilianJR/epiCRealism` (**CreativeML OpenRAIL-M**).
- **Permissions**: 100% permissive open-source for commercial use, private deployment, modification, abliteration, and redistribution.
