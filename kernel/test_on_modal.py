#!/usr/bin/env python3
"""Run the kernel package's tests and benchmark on a Modal H100.

    modal run kernel/test_on_modal.py                 # the local build in kernel/build/
    modal run kernel/test_on_modal.py --snapshot DIR  # a downloaded snapshot of yhna/flashmask3-kernel

PyTorch 2.14 / CUDA 13.0 to match the torch214-cu130 build variant. About 5 minutes of
H100 time (~$0.4); the function stops after 30 minutes. Output goes to logs/h100/kernel_test.log.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.0", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("kernels==0.19.1", "pytest==8.4.2", "numpy<2.4", "huggingface_hub")
    .add_local_dir(str(ROOT / "kernel"), remote_path="/root/repro/kernel",
                   ignore=["result", "flashmask3_cuda", "**/__pycache__"], copy=True)
    .add_local_file(str(ROOT / "scripts" / "fast_sparsity.py"), "/root/repro/scripts/fast_sparsity.py", copy=True)
)
SNAPSHOT = os.environ.get("FLASHMASK3_SNAPSHOT")
if SNAPSHOT:
    image = image.add_local_dir(SNAPSHOT, remote_path="/root/snapshot", copy=True)
app = modal.App("flashmask3-kernel-test", image=image)


@app.function(gpu="H100", timeout=30 * 60, retries=0)
def run(snapshot: bool) -> str:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env["FLASHMASK3_KERNEL_DIR"] = "/root/snapshot" if snapshot else "/root/repro/kernel"
    out = []
    for cmd in (["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                ["python", "-m", "pytest", "-q", "kernel/tests"],
                ["python", "kernel/benchmarks/benchmark.py"]):
        p = subprocess.run(cmd, cwd="/root/repro", env=env, capture_output=True, text=True)
        out.append(f"$ {' '.join(cmd)}\n{p.stdout}{p.stderr}(exit {p.returncode})\n")
        print(out[-1], flush=True)
    return "\n".join(out)


@app.local_entrypoint()
def main(snapshot: str = "") -> None:
    if snapshot and os.environ.get("FLASHMASK3_SNAPSHOT") != snapshot:
        raise SystemExit("set FLASHMASK3_SNAPSHOT to the same folder (it is baked into the image)")
    text = run.remote(bool(snapshot))
    d = ROOT / "logs" / "h100"
    d.mkdir(parents=True, exist_ok=True)
    (d / ("kernel_test_hub.log" if snapshot else "kernel_test.log")).write_text(text, encoding="utf-8")
