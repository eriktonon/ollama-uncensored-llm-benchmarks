# Verified Community Consumer GPU Leaderboard Guide

Datacenter GPUs (`H100 80GB`, `A100 80GB`, `RTX PRO 6000 Blackwell 96GB`) establish a clean ceiling for intrinsic model precision and zero-offload token throughput, yet daily local agent workflows run on consumer discrete GPUs (`RTX 3060` to `RTX 5090`, `Radeon RX 7800 XT` to `RX 7900 XTX`) and unified memory APUs (`Apple M1-M4`, `AMD Ryzen AI Max+ 395 Strix Halo`).

The Community Consumer GPU Leaderboard aggregates cryptographically digest-matched local runs inside `data/runs/community/<sha256_12>.json` and renders them inside the [Interactive GPU & Task Observatory](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/).

---

## Hardware Tier Taxonomy (`AD-2`)

Every official and community benchmark record is classified into one of six orthogonal hardware tiers defined in `data/schema/gpu_specs.v2.json`:

| `hw_tier` Identifier | VRAM / Memory Envelope | Representative Hardware SKUs |
| :--- | :---: | :--- |
| `tier_entry_8g_15g` | `8 GB - 15 GB` Discrete | RTX 4060 8GB, RTX 3060 12GB, RTX 4070 12GB, Tesla T4 15GB, RX 7600 8GB |
| `tier_consumer_16g` | `16 GB` Discrete | RTX 5080 16GB, RTX 4080 Super 16GB, RTX 4070 Ti Super 16GB, RX 7800 XT / 9070 XT 16GB |
| `tier_prosumer_24g_32g` | `24 GB - 32 GB` Discrete | RTX 3090 24GB, RTX 4090 24GB, RTX 5090 32GB, RX 7900 XTX 24GB, NVIDIA L4 24GB |
| `tier_dc_40g_48g` | `40 GB - 48 GB` Datacenter | NVIDIA A100-SXM4 40GB, L40S 48GB, RTX 6000 Ada 48GB |
| `tier_dc_80g_96g` | `80 GB - 96 GB` Datacenter | NVIDIA H100 80GB, A100-SXM4 80GB, RTX PRO 6000 Blackwell 96GB |
| `tier_unified_apu` | `16 GB - 192 GB` Unified | Apple M1/M2/M3/M4 (Pro/Max/Ultra Metal), AMD Ryzen AI Max+ 395 Strix Halo |

---

## Residency Classification & Speed Ranking Quarantine

To prevent PCIe CPU-offload runs from polluting GPU speed comparisons, `ollama-bench` inspects Ollama's `/api/ps` telemetry (`size_vram` vs total `size`) during active inference and assigns one of four residency states:

| `residency_mode` | Detection Condition | Eligible for Speed Leaderboards? |
| :--- | :--- | :---: |
| `full_vram` | Discrete CUDA/ROCm GPU with `gpu_offload_pct >= 99.0%` | ✅ Yes |
| `unified_memory` | Apple Metal or AMD APU unified pool with zero swap spill | ✅ Yes (`tier_unified_apu`) |
| `partial_cpu_offload` | `0.0% < gpu_offload_pct < 99.0%` (layers split across PCIe + host RAM) | ❌ Quarantined (`excluded_from_speed_ranking: true`) |
| `cpu_only` | `gpu_offload_pct == 0.0%` (pure DDR4/DDR5 CPU execution) | ❌ Quarantined (`excluded_from_speed_ranking: true`) |

---

## How the 5 Verification Gates Protect Leaderboard Integrity

Every JSON file submitted to `data/runs/community/` is audited by `cargo run -p ollama-bench -- verify --check-registry` in GitHub Actions CI:

```mermaid
flowchart TD
    Run["ollama-bench run eriktonon/repo:tag"] --> G1{"1. Schema v2 Valid?"}
    G1 -->|No| Reject["CI Rejects PR"]
    G1 -->|Yes| G2{"2. SHA-256 Matches registry.ollama.ai?"}
    G2 -->|No| Reject
    G2 -->|Yes| G3["3. Classify /api/ps VRAM Residency"]
    G3 --> G4{"4. Decode <= 1.15x Roofline Bandwidth?"}
    G4 -->|No| Reject
    G4 -->|Yes| G5{"5. Zero RFC1918 / Local Path / PII?"}
    G5 -->|No| Reject
    G5 -->|Yes| Compile["ollama-bench compile -> Observatory Live"]
```

### Roofline Bandwidth Physics Equation (Gate 4)

Autoregressive `batch=1` token generation is memory-bandwidth bound. Every generated token must read the active quantized weight bytes from GPU memory at least once. Gate 4 computes the theoretical physical ceiling from `gpu_specs.v2.json` and rejects spoofed numbers exceeding `1.15x` of physical bandwidth:

```text
Max_Physical_Decode_Tok_s = 1.15 * (GPU_Memory_Bandwidth_GBps / Active_Weight_Bytes_GB)
```

For example, on an `RTX 4090` (`1,008 GB/s` GDDR6X) running `eriktonon/qwen3-coder-uncensored:30b-a3b` (`3.0B` active parameters in `Q4_K_M`, `~1.85 GB` active weight bytes read per token), the Roofline ceiling is `1.15 * (1008 / 1.85) = 626.6 tok/s`, whereas on a dense `24B` `Q4_K_M` build (`~14.3 GB` active bytes per token) the physical ceiling is `1.15 * (1008 / 14.3) = 81.1 tok/s`.

---

## Submitting Your GPU Run

Follow the step-by-step instructions in [`CONTRIBUTING.md`](../CONTRIBUTING.md) to benchmark your card in under 2 minutes:

```bash
cargo run -p ollama-bench -- run eriktonon/devstral2-uncensored:24b
cargo run -p ollama-bench -- verify data/runs/community/*.json --check-registry
```

Once merged, GitHub Actions runs `ollama-bench compile` and publishes your verified hardware datapoint directly to [`https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/`](https://eriktonon.github.io/ollama-uncensored-llm-benchmarks/).
