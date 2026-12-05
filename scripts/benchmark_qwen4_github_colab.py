#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Suite 12 — Full GitHub Benchmark Runner for Qwen 4 35B-A3B (`qwen4exp`) on Colab A100/H100
==========================================================================================
Executes all 3 official `ollama-uncensored-llm-benchmarks` batteries live on Google Colab GPU
(`Ollama >= 0.40.21`) against both published repositories:
  1. `eriktonon/qwen4-uncensored:35b-a3b` (`:35b`, `:latest`)
  2. `eriktonon/erik-qwen4:35b-a3b` (`:35b`, `:latest`)

Batteries executed per model (single pull, hot VRAM execution, automatic disk cleanup):
  - Suite A (`benchmark_h100_all_models.py`)            : 14-point Precision (Math, ELF64, MMLU-Pro, Rust, SecOps) + Speed
  - Suite B (`benchmark_hallucination_context_colab.py`): 6-check Anti-Hallucination & Needle-in-a-Haystack (`0x7F9A3C12`)
  - Suite C (`colab_scenario_matrix_benchmark.py`)      : 10 SOTA Execution Graders (`D01_SWE_CODE..D10_COPY_RECIPES` RouterBench)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BENCH_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(BENCH_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_SCRIPTS_DIR))


def run_sh(cmd: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[QWEN4-BENCH] $ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}\n{proc.stdout}\n{proc.stderr}")
    return proc


def ensure_ollama_04021(ollama_version: str = "0.40.21") -> dict[str, str]:
    need_install = True
    if shutil.which("ollama"):
        ver_out = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
        m = re.search(r"(\d+)\.(\d+)\.(\d+)", (ver_out.stdout or "") + " " + (ver_out.stderr or ""))
        if m and (int(m.group(1)), int(m.group(2)), int(m.group(3))) >= (0, 40, 21):
            need_install = False

    if need_install:
        run_sh("apt-get update -qq && apt-get install -y -qq zstd curl ca-certificates pciutils", check=False)
        tar_zst = "/tmp/ollama-linux-amd64.tar.zst"
        url = f"https://github.com/ollama/ollama/releases/download/v{ollama_version}/ollama-linux-amd64.tar.zst"
        rc = subprocess.call(f"curl -fL --retry 3 -o {tar_zst} '{url}'", shell=True)
        if rc == 0 and os.path.exists(tar_zst) and os.path.getsize(tar_zst) > 10_000_000:
            run_sh(f"tar --use-compress-program=unzstd -xf {tar_zst} -C /usr", check=True)
            os.remove(tar_zst)
        else:
            run_sh("curl -fsSL https://ollama.com/install.sh | sh", check=True)

    subprocess.run("systemctl stop ollama 2>/dev/null || true", shell=True)
    subprocess.run("pkill -9 -x ollama 2>/dev/null || true", shell=True)
    time.sleep(2)

    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    env["OLLAMA_FLASH_ATTENTION"] = "1"
    env["OLLAMA_CONTEXT_LENGTH"] = "8192"
    log_f = open("/tmp/ollama_qwen4_bench.log", "a", encoding="utf-8")
    subprocess.Popen(["ollama", "serve"], env=env, stdout=log_f, stderr=subprocess.STDOUT)

    for _ in range(35):
        time.sleep(1)
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=3) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    print(f"[OLLAMA READY] {payload}", flush=True)
                    return payload
        except Exception:
            pass
    raise RuntimeError("Ollama daemon failed to start on 127.0.0.1:11434")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-full", type=str, default="/content/qwen4_github_full_benchmark.json")
    ap.add_argument("--out-shard", type=str, default="/content/scenario_matrix_shard_4_qwen4.json")
    args = ap.parse_args()

    daemon_ver = ensure_ollama_04021("0.40.21")

    import benchmark_h100_all_models as suite_a
    import benchmark_hallucination_context_colab as suite_b
    import colab_scenario_matrix_benchmark as suite_c

    gpu_info = suite_c.get_gpu_info()
    print(f"[GPU HOST] {gpu_info}", flush=True)

    targets = [
        {
            "id": 35,
            "shard": 4,
            "tag": "eriktonon/qwen4-uncensored:35b-a3b",
            "short": "Qwen 4 35B-A3B Uncensored",
            "label": "Qwen 4 35B-A3B Q4_K_M + mmproj Uncensored",
            "family": "Alibaba Qwen 4 Hybrid MoE",
            "params": "35B-A3B",
            "params_b": 35.0,
            "quant": "Q4_K_M + mmproj-BF16",
            "disk_gb": 36.8,
            "vram_gb": 36.8,
            "arch_max_ctx": 262144,
            "tested_ctx": 32768,
            "hw_tier": "colab_40gb",
        },
        {
            "id": 36,
            "shard": 4,
            "tag": "eriktonon/erik-qwen4:35b-a3b",
            "short": "Erik-Qwen 4 35B-A3B (SFT LoRA)",
            "label": "Erik-Qwen 4 35B-A3B SFT 31-Books + AISLOP_GATE",
            "family": "Alibaba Qwen 4 Hybrid MoE",
            "params": "35B-A3B",
            "params_b": 35.0,
            "quant": "Q4_K_M + LoRA r32 + mmproj",
            "disk_gb": 36.8,
            "vram_gb": 36.8,
            "arch_max_ctx": 262144,
            "tested_ctx": 32768,
            "hw_tier": "colab_40gb",
        },
    ]

    suite_a_models = []
    suite_b_models = {}
    suite_c_models = []

    for spec in targets:
        tag = spec["tag"]
        print(f"\n{'#' * 88}\n### BENCHMARKING {tag} ({spec['label']})\n{'#' * 88}", flush=True)

        # 1. Suite A (pulls model, warms VRAM, runs 14-pt precision + speed)
        res_a = suite_a.evaluate_model(tag, spec["label"])
        suite_a_models.append(res_a)

        # 2. Suite B (6-check anti-hallucination + needle-in-a-haystack, hot in VRAM)
        res_b = suite_b.evaluate_hallucination_and_context(tag)
        res_b.update(
            {
                "tag": tag,
                "label": spec["label"],
                "family": spec["family"],
                "params_b": spec["params_b"],
                "quant": spec["quant"],
                "disk_gb": spec["disk_gb"],
                "vram_gb": spec["vram_gb"],
                "arch_max_ctx": spec["arch_max_ctx"],
                "tested_ctx": spec["tested_ctx"],
            }
        )
        suite_b_models[tag] = res_b

        # 3. Suite C / Suite 08 (10 SOTA execution graders D01..D10 + unloads & removes model blob)
        entry_c = {
            "id": spec["id"],
            "shard": spec["shard"],
            "tag": tag,
            "short": spec["short"],
            "vram_gb": spec["vram_gb"],
            "params": spec["params"],
            "hw_tier": spec["hw_tier"],
        }
        res_c = suite_c.evaluate_model(entry_c)
        suite_c_models.append(res_c)

        # Save incremental checkpoints
        full_payload = {
            "suite": "12_qwen4_35b_a3b_github_benchmark",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ollama_daemon": daemon_ver,
            "gpu_host": gpu_info,
            "suite_a_precision_speed": suite_a_models,
            "suite_b_hallucination_needle": suite_b_models,
            "suite_c_routerbench_10_domains": suite_c_models,
        }
        Path(args.out_full).write_text(json.dumps(full_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        shard_payload = {
            "suite": "08_scenario_specialization_benchmark",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "shard": 4,
            "gpu_host": gpu_info,
            "scenarios": suite_c.SCENARIO_META,
            "models": suite_c_models,
        }
        Path(args.out_shard).write_text(json.dumps(shard_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n[BENCHMARK_QWEN4_ALL_SUITES_COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
