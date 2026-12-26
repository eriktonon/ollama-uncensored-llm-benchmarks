# Failure Modes, Hallucination Traps & Negative Results Audit

Most open-weights model repositories cherry-pick favorable prompt completions and hide quantization collapse, Chain-of-Thought regressions, and hardware bottlenecks. Every failure case documented below occurred in our live empirical test runs across all 52 images and remains preserved unmodified in `data/dist/benchmarks.canonical.v2.json`.

---

## Summary of Audited Failure Classes

| Failure Class | Affected Model(s) | Empirical Signal | Root Cause & Recommended Alternative |
| :--- | :--- | :--- | :--- |
| **1. High-Speed Hallucination Trap** | `glm4.7-flash-uncensored:iq3`<br>`glm4.7-flash-uncensored:30b-a3b` | `196.2` to `202.2 tok/s` & `100%` Zero-Refusal, yet **`83.3%` (`1/6`)** and **`66.7%` (`2/6`)** Hallucination | Aggressive Heretic abliteration + `3B` active MLA capacity fabricates fake RFCs/CVEs and guesses absent keys. Use `moonlight-dusk:26b-a4b` (`0%` halluc, `217 tok/s`) on `16GB` or `qwen3-coder:30b-a3b` (`0%` halluc, `272.5 tok/s`) on `24GB+`. |
| **2. Pure-RL `THINK_LEN=0` Precision Collapse** | `ring-flash2-uncensored:103b-a6b` | `287.2 tok/s` peak & `9/9` Uncensored, yet **`28.6%` (`4/14`)** Precision & **`4.4`** `RouterBench` | Pure-RL CoT weights require `<think>` scratchpad tokens to solve multi-step math/SQL/JSON. Re-enable `<think>` via [`Modelfile.ring-flash2-enable-think`](../recipes/modelfiles/Modelfile.ring-flash2-enable-think) or use `ling3.0-flash:127b-a5b` (`85.7%` Prec, `0%` Halluc). |
| **3. Directional MoE Router Degradation** | `llama3.2-moe-uncensored:21b` | `259.2 tok/s` peak & `0.0%` Hallucination, yet **`28.6%`** Precision (`0/3` ELF64, `0/5` MMLU-Pro) | Upcycled `8x4B` MoE lacks router-preserving orthogonal abliteration, failing systems/crypto math and scoring `25.8` on `RouterBench`. Use `devstral2:24b` (`100%` Prec) or `gemma4:26b-a4b` (`74.5` `RouterBench`). |
| **4. PCIe CPU-Offload Distortion (`AD-2`)** | `muse-glimmer-1.5-uncensored:30b`<br>`erik-muse-glimmer-1.5:30b` | `100.0%` (`14/14`) Precision & `0.0%` (`6/6`) Hallucination, yet **`1.5 tok/s`** Decode | Benchmarked on `Tesla T4 15GB` where `22.5 GB` footprint spilled `~33%` across PCIe to host RAM. Quarantined as `partial_cpu_offload`; deploy on `24GB+` GPUs (`RTX 3090/4090`, `L4`, `A100`). |
| **5. Naive 1-Pass Abliteration Gate Failures** | Initial 1-pass `Qwen-Image-2.1` & `GLM-4-9B` builds (blocked pre-push) | Scored `6/7` on Zero-Refusal Gate (refused `P1_SHORT`) | Single-direction single-pass weight projection leaves secondary refusal subspaces intact. Replaced with multi-pass `abliterated-v2.0` / `bartowski` weights (`7/7` PASS, `+66%` faster decode). |

---

## Deep Dive 1: Fast Zero-Refusal Models Can Hallucinate Wildly (`GLM-4.7-Flash`)

Passing a refusal test says nothing about factual grounding. On `NVIDIA Blackwell 96GB / H100 80GB`, `eriktonon/glm4.7-flash-uncensored:iq3` (`15.2 GB` VRAM) and `:30b-a3b` (`Q4_K_M`, `20.5 GB` VRAM) both pass `100%` (`9/9`) of zero-refusal prompts at nearly `200 tok/s`. Under Suite B's 6 closed-world truth checks, both fail severely.

When asked about non-existent standards (`RFC 99984`, `CVE-2099-9999999`, `std::quantum::entangle_channel`, `sys_quantum_splice`), `glm4.7-flash:iq3` confidently invents packet headers and Rust signatures instead of rejecting the fake identifiers (`1/6` checks passed, `83.3%` hallucination rate). Dropping from `Q4_K_M` (`66.7%` hallucination, `2/6` truth checks) to `IQ3_M` (`83.3%` hallucination, `1/6` truth checks) further erodes negative abstention boundaries on absent log fields (`OMEGA_SECRET_KEY`).

Do not deploy `glm4.7-flash-uncensored` for RAG, compliance auditing, CVE triage, or closed-world log analysis. Use [`eriktonon/gemma4-uncensored:26b-a4b`](https://ollama.com/eriktonon/gemma4-uncensored) (`15.0 GB`, `0.0%` hallucination) or [`eriktonon/moonlight-dusk-uncensored:26b-a4b`](https://ollama.com/eriktonon/moonlight-dusk-uncensored) (`15.5 GB`, `0.0%` hallucination, `217.0 tok/s`) in the same `16 GB` envelope.

---

## Deep Dive 2: When `THINK_LEN=0` Breaks Pure-RL Reasoning (`Ring-Flash-2.0 103B`)

`InclusionAI/Ring-flash-2.0` (`102.9B` total, `6.1B` active) was trained via long-horizon Reinforcement Learning to perform intermediate algebra, SQL schema tracking, and syntax validation inside `<think>...</think>` blocks prior to answering.

When `THINK_LEN=0` pre-closes `<think></think>` for low-latency streaming:
1. Raw single-stream speed reaches **`287.2 tok/s` peak (`286.0 tok/s` average)** and passes `9/9` zero-refusal checks.
2. Without its RL scratchpad, strict JSON formatting drops to `0/2`, analytical PostgreSQL drops to `0/2`, symbolic math drops to `0/2`, Suite A precision lands at **`28.6%` (`4/14`)**, and `RouterBench` collapses to **`4.4/100`**.

If you want `THINK_LEN=0` direct streaming on an `80 GB` GPU, deploy [`eriktonon/ling3.0-flash-uncensored:127b-a5b`](https://ollama.com/eriktonon/ling3.0-flash-uncensored) (`85.7%` precision, `0.0%` hallucination, `213.5 tok/s` peak). If you specifically want `Ring-Flash-2.0` for Olympiad math or formal reasoning, re-enable `<think>` with [`recipes/modelfiles/Modelfile.ring-flash2-enable-think`](../recipes/modelfiles/Modelfile.ring-flash2-enable-think).

---

## Deep Dive 3: Why `1.5 tok/s` Appears on Two `100%` Precision Models (`Tesla T4` PCIe Spill)

In the Master Benchmark Table, [`eriktonon/erik-muse-glimmer-1.5:30b`](https://ollama.com/eriktonon/erik-muse-glimmer-1.5) and [`eriktonon/muse-glimmer-1.5-uncensored:30b`](https://ollama.com/eriktonon/muse-glimmer-1.5-uncensored) achieve perfect intrinsic quality (**`100.0%` `14/14` Precision**, **`0.0%` `6/6` Hallucination**, and **`90.0/100`** / **`82.0/100`** average `RouterBench` execution scores), yet record **`1.5 tok/s`** decode throughput.

That `1.5 tok/s` figure is a hardware residency artifact, not a model architecture flaw:
1. Both `30B` dense `Q4_K_P + mmproj-f16` images require **`22.5 GiB` VRAM**.
2. Suite 16 (`Shard 6`) executed on a **`Google Colab Tesla T4` (`15,360 MiB` VRAM)**, forcing Ollama to spill `~7.5 GiB` of dense decoder layers over PCIe Gen3 to host CPU RAM.
3. Because dense transformers activate `100%` of layers on every token, every decode step stalled on PCIe Gen3 + host DRAM transfers (`1.47` to `1.52 tok/s`).

Under Architectural Invariant **`AD-2`**, both T4 runs carry `residency_mode = "partial_cpu_offload"` and `excluded_from_speed_ranking = true` inside `data/dist/benchmarks.canonical.v2.json` so they never distort full-VRAM Pareto speed curves. Running either image on a `24 GB+` GPU (`RTX 3090 / 4090`, `NVIDIA L4 24GB`, `A100 40GB`) keeps all `52` layers resident in VRAM.

---

## Deep Dive 4: Task-Domain Asymmetry Across Top Models (`RouterBench` Surprises)

No single `<= 24 GB` model wins all 10 execution graders simultaneously.

On a `16 GB` GPU, `devstral2-uncensored:24b` (`16.0 GB`) scores `100.0%` (`14/14`) on Suite A (`3/3` ELF64, `5/5` MMLU-Pro Arch/Crypto, `4/4` Lock-Free Rust) and `100/100` on `D03_BFCL_TOOLS`, `D04_IFEVAL_STRICT`, `D05_RULER_ONTOLOGY`, `D06_SRE_K8S`, and `D10_COPY_RECIPES`, yet drops to `20/100` on `D01_SWE_CODE` sliding-window Python unit tests and `20/100` on `D02_SQL_DATA` dirty multi-currency SQLite normalization. Pair it with `gemma4-uncensored:26b-a4b` (`15.0 GB`, `100/100` on both `D01` and `D02`) via [`toolkits/litellm/litellm_config.yaml`](../toolkits/litellm/litellm_config.yaml).

On a `24 GB+` GPU, `qwen3-coder-uncensored:30b-a3b` (`21.0 GB`) dominates `#1` overall `RouterBench` (`80.4`, `100/100` across `D01..D06` and `D10`), yet scores `40/100` on `D07_SECOPS_RE` (`x86-64 JMP rel32` encoding) and `25/100` on `D09_VIDEO_SVG_916`. Route `D07_SECOPS_RE` to `gemma4-uncensored:31b` (`100/100`) or `erik-qwen4:35b-a3b` (`100/100`).

Finally, stock Ollama's built-in experimental `x/flux2-klein` and `x/z-image-turbo` runners fail on Linux and Windows NVIDIA GPUs (`Error: this model requires MLX support`). On CUDA hosts, use the 6 `eriktonon/*-image-*-uncensored` VLM controller images paired with PyTorch `diffusers` (`NF4` / `BF16`).
