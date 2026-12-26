# Contributing Consumer GPU Benchmarks & Toolkits

Community benchmark submissions keep hardware recommendations honest across consumer discrete GPUs (NVIDIA RTX 30/40/50 series, AMD Radeon RX 7000/9000) and unified memory systems (Apple M1/M2/M3/M4, AMD Ryzen AI Max+ 395 Strix Halo). Every submission is verified deterministically in CI using `crates/ollama-bench` without manual spreadsheet edits.

## Prerequisites

1. A running local [Ollama](https://ollama.com) instance (`0.40.11+`, or `0.40.25+` for `muse-glimmer` / `qwen4exp` architectures) listening on `http://127.0.0.1:11434`.
2. At least one pulled `eriktonon/<repo>:<tag>` image matching the official `ollama.com/eriktonon` SHA-256 manifest digest.
3. Either a prebuilt `ollama-bench` release binary from [GitHub Releases](https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/releases) or Rust `1.88+` (`cargo`) to run from source.

## Option A: Run With Cargo From Source

Clone the repository and execute a verified local benchmark run against any published `eriktonon/*` tag:

```bash
git clone https://github.com/eriktonon/ollama-uncensored-llm-benchmarks.git
cd ollama-uncensored-llm-benchmarks

# Pull the target model first so disk I/O does not skew warm prefill/decode metrics
ollama pull eriktonon/devstral2-uncensored:24b

# Execute deterministic greedy benchmark (temperature=0.0, seed=42) and emit JSON
cargo run -p ollama-bench -- run eriktonon/devstral2-uncensored:24b
```

By default, `ollama-bench run` queries `/api/show` and `/api/ps` to capture the exact GGUF SHA-256 digest and VRAM offload ratio (`size_vram / size`), executes warm prefill and decode probes, strips all local paths and private IP addresses, and writes a content-addressed record to `data/runs/community/<sha256_12>.json`.

## Option B: Run With Prebuilt Release Binary

If you do not have a local Rust toolchain installed, download the standalone static binary for Linux, macOS (Apple Silicon), or Windows:

```bash
# Example on Linux x86_64 or macOS arm64
chmod +x ./ollama-bench
./ollama-bench run eriktonon/qwen3.8-uncensored:9b --out-dir ./community-out
./ollama-bench verify ./community-out/*.json --check-registry
```

## Submitting Your Benchmark

You can submit the generated `<sha256_12>.json` file through either workflow below.

### 1. Pull Request Into `data/runs/community/` (Recommended)

Because every file in `data/runs/community/<sha256_12>.json` is content-addressed by its canonical SHA-256 prefix, community PRs never conflict with each other.

```bash
git checkout -b bench/rtx4090-qwen3-coder
cargo run -p ollama-bench -- verify data/runs/community/*.json --check-registry
git add data/runs/community/
git commit -m "bench(community): add verified RTX 4090 24GB run for qwen3-coder-uncensored:30b-a3b"
git push origin bench/rtx4090-qwen3-coder
```

Do not edit `data/dist/benchmarks.canonical.v2.json` or `assets/*.svg` manually in community benchmark PRs unless you also run `cargo run -p ollama-bench -- compile`. Maintainers and CI re-derive `data/dist/` deterministically on merge.

### 2. GitHub Issue Form Submission

If you ran the standalone `ollama-bench` binary without cloning the repository, open a **Community GPU Benchmark Submission** issue on GitHub and paste the raw JSON block printed to stdout (or attach `<sha256_12>.json`). Automated CI validates the payload across all 5 gates and opens a bot PR into `data/runs/community/`.

## The 5 Automated CI Verification Gates

Every file inside `data/runs/community/` must pass `cargo run -p ollama-bench -- verify --check-registry` before merge:

| Gate | Rule Enforced | Failure Condition |
| :--- | :--- | :--- |
| **1. Schema v2 Contract** | Matches `data/schema/benchmark.schema.v2.json` types, bounds, and UTC timestamp format. | Missing fields, negative speeds, or unmapped `hw_tier`. |
| **2. Registry SHA-256 Digest** | `verified_gguf_sha256` matches the official layer digest on `registry.ollama.ai/v2/eriktonon/<repo>/manifests/<tag>`. | Repackaged, re-quantized, or unverified local Modelfile weights. |
| **3. VRAM Residency Quarantine** | Inspects `/api/ps` `gpu_offload_pct` (`size_vram / size`). Runs below `99.0%` on discrete GPUs force `residency_mode = "partial_cpu_offload"` and `excluded_from_speed_ranking = true`. | PCIe CPU-offload runs claiming `full_vram` status. |
| **4. Roofline Physics Ceiling** | Enforces `avg_decode_tok_s <= 1.15 * (gpu_mem_bw_gbps / active_weight_bytes_gb)` against `data/schema/gpu_specs.v2.json`. | Fabricated token speeds exceeding physical memory bandwidth limits (with `15%` allowance for speculative/cache effects). |
| **5. Zero-PII & OPSEC Sanitizer** | Rejects payloads containing RFC1918 private IPs, local `$HOME` / Windows user paths, MAC addresses, or non-ASCII hostname leaks. | Any private network string or local filesystem path present in JSON. |

## Contributing Agent Toolkits & Foundry Recipes

Improvements to [`toolkits/`](toolkits/) (LiteLLM, RooCode, Cline, Continue.dev, OpenWebUI) and [`recipes/`](recipes/) (`Modelfile.*` templates, GGUF `THINK_LEN=0` header patterns, system prompts) are welcome via Pull Request under the repository's [Apache-2.0 License](LICENSE):

1. Test configurations against stock Ollama with `temperature: 0.0` (for deterministic coding/SecOps tasks) and confirm zero `<think>` parser stalls (`THINK_LEN=0`).
2. Keep YAML and JSON files strictly valid (`jq .` / `yamllint`) and free of personal API keys or private endpoints (`use http://127.0.0.1:11434`).
3. Use Conventional Commits (`docs:`, `feat(toolkits):`, `feat(recipes):`, `bench(community):`).
