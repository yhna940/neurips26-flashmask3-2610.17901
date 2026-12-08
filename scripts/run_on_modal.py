#!/usr/bin/env python3
"""Run the FlashMask-3 single-GPU benchmarks on Modal H100s and save the results locally.

    modal run scripts/run_on_modal.py --stage check            # correctness + mask cross-check
    modal run scripts/run_on_modal.py --stage smoke            # every method, 8K, first sample, 3 iters
    modal run scripts/run_on_modal.py --stage bench --methods flashmask3 flashmask \
        --seqs 8K 32K 128K                                     # the measurement

Three images, one per software stack the paper used:
- `paddle`: PaddlePaddle 3.4.0 (cu129 wheel), whose libflashmaskv2.so is FlashMask-3 at
  flash-attention 1f3e4bb and whose libflashattn.so is FlashMask (methods flashmask3, flashmask);
- `torch`:  PyTorch 2.8.0 for FlexAttention, plus FA3 from kernels-community/flash-attn3
  (methods flex, fa3);
- `magi`:   MagiAttention d97b72 built in NGC PyTorch 25.10 (CUDA 13.0), as its README
  recommends (method magi).

Each method runs in its own container (one H100 each). Every container first records its
GPU (name, UUID, driver) and a bf16 matmul calibration, so methods measured on different
physical H100s can be compared. Stdout streams to the terminal and to
logs/h100/<stage>_<method>.log; `CELL` lines become results/nvidia_h100_80gb_hbm3/<method>.json
for --stage bench.

Cost bound: H100 at ~$4/hour. A function stops after `--timeout-min` minutes (default 90,
i.e. at most ~$6 per method container); retries are off. It uses whichever Modal
workspace the local CLI is logged in to; no token is stored here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REMOTE = "/root/repro"
SRC_IGNORE = [".git", ".cache", ".venv", "**/__pycache__", "**/*.pyc", "results", "logs", "explainer", "kernel",
              "third_party/test_flashmask"]

PADDLE_WHEEL = ("https://paddle-whl.cdn.bcebos.com/stable/cu129/paddlepaddle-gpu/"
                "paddlepaddle_gpu-3.4.0-cp312-cp312-linux_x86_64.whl")
PADDLE_WHEEL_SHA256 = "2b950cffd8cb88b384867b7acd07ea15e08f3dfb4612d8ed92232cc430f8d343"
ATTN_GYM_COMMIT = "d955666e83acbb0e272d3e35db4cdba77a3c31f6"  # 2025-09-09: works with PyTorch 2.8 (later commits import torch 2.9 AuxRequest)
FA3_REVISION = "e29f138fc363b396e5d2706c8a5f6fa7d36f41e0"
MAGI_COMMIT = "d97b726bd74c6a2e258fe8608a652e6eb355fa2f"
# The authors' harness has no license file, so it is fetched here instead of redistributed
# (same commit as scripts/fetch_harness.sh).
HARNESS_COMMIT = "5003ea867f74f066735f658120227bf9e08fbb1a"
HARNESS_DIR = "/opt/test_flashmask"
HARNESS_PIP = ["numpy<2.4", "tabulate==0.9.0", "jsonargparse==4.40.0", "einops==0.8.1"]


def with_source(image: modal.Image) -> modal.Image:
    return (
        image.run_commands(
            f"git init -q {HARNESS_DIR}",
            f"git -C {HARNESS_DIR} fetch -q --depth 1 https://github.com/umiswing/test_flashmask.git {HARNESS_COMMIT}",
            f"git -C {HARNESS_DIR} checkout -q FETCH_HEAD",
            f"test $(git -C {HARNESS_DIR} rev-parse HEAD) = {HARNESS_COMMIT}",
        )
        .env({"PYTHONUNBUFFERED": "1", "TEST_FLASHMASK_DIR": HARNESS_DIR})
        .add_local_dir(str(ROOT), remote_path=REMOTE, ignore=SRC_IGNORE)
    )


paddle_image = with_source(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "git")
    .run_commands(
        f"curl -sSfL -o /tmp/paddlepaddle_gpu-3.4.0-cp312-cp312-linux_x86_64.whl {PADDLE_WHEEL}",
        f"echo '{PADDLE_WHEEL_SHA256}  /tmp/paddlepaddle_gpu-3.4.0-cp312-cp312-linux_x86_64.whl' | sha256sum -c -",
        "pip install /tmp/paddlepaddle_gpu-3.4.0-cp312-cp312-linux_x86_64.whl && rm /tmp/*.whl",
    )
    .pip_install(*HARNESS_PIP)
)

torch_image = with_source(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("kernels==0.19.1", *HARNESS_PIP)
    # attention-gym's hatch-vcs build cannot parse its own tags, so use the checkout as source.
    .run_commands("git clone https://github.com/meta-pytorch/attention-gym.git /opt/attention-gym",
                  f"cd /opt/attention-gym && git checkout {ATTN_GYM_COMMIT}")
    .env({"PYTHONPATH": "/opt/attention-gym"})
    # The kernel-type Hub API no longer serves a PyTorch 2.8 build of flash-attn3, so the
    # torch28 build of the pinned revision is fetched once and loaded with get_local_kernel.
    .run_commands(
        "python -c \"from huggingface_hub import snapshot_download; snapshot_download("
        f"'kernels-community/flash-attn3', revision='{FA3_REVISION}', local_dir='/opt/flash-attn3', "
        "allow_patterns=['build/torch28-cxx11-cu128-x86_64-linux/*'])\""
    )
)

magi_image = with_source(
    modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.10-py3")
    .run_commands(
        "git clone https://github.com/SandAI-org/MagiAttention.git /opt/magi",
        f"cd /opt/magi && git checkout {MAGI_COMMIT} && git submodule update --init --recursive",
        "cd /opt/magi && pip install -r requirements.txt",
        # Hopper only, single-GPU kernels only (the comm extension is for context parallelism).
        "cd /opt/magi && MAGI_ATTENTION_BUILD_COMPUTE_CAPABILITY=90 MAGI_ATTENTION_SKIP_MAGI_ATTN_COMM_BUILD=1 "
        "MAX_JOBS=16 NVCC_THREADS=2 pip install --no-build-isolation . 2>&1 | tail -40",
    )
    .pip_install(*HARNESS_PIP)
)

app = modal.App("flashmask3-2610-17901")
# Every run also streams its output to this volume, so a run started with `modal run
# --detach` survives a lost local connection; `--stage fetch --tags ...` collects it.
runs = modal.Volume.from_name("flashmask3-repro-runs", create_if_missing=True)

PROBE = r"""
import json, subprocess, time, importlib
info = {"nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.max.sm,power.limit",
        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()}
for mod in ("paddle", "torch", "triton", "magi_attention", "kernels"):
    try:
        m = importlib.import_module(mod)
        info[mod] = getattr(m, "__version__", "?")
        if mod == "paddle":
            info["paddle_commit"] = m.version.commit; info["paddle_cuda"] = m.version.cuda()
        if mod == "torch":
            info["torch_cuda"] = m.version.cuda
    except Exception as e:
        info[mod] = None
try:
    import torch
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn_like(a)
    fw = "torch"
except Exception:
    import paddle
    a = paddle.randn([8192, 8192]).astype("bfloat16"); b = paddle.randn([8192, 8192]).astype("bfloat16")
    torch = None; fw = "paddle"
mm = (lambda: a @ b)
sync = (torch.cuda.synchronize if torch else __import__("paddle").device.synchronize)
for _ in range(20): mm()
sync(); t = time.perf_counter()
for _ in range(100): mm()
sync(); dt = (time.perf_counter() - t) / 100
info["calibration_bf16_matmul_8192_tflops"] = round(2 * 8192**3 / dt / 1e12, 1)
info["calibration_framework"] = fw
print("META " + json.dumps(info), flush=True)
"""


def stream(cmd: list[str], sink=None) -> dict:
    lines: list[str] = []
    t0 = time.time()
    with subprocess.Popen(cmd, cwd=f"{REMOTE}/scripts", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"}) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
            if sink:
                sink(line)
    return {"returncode": proc.returncode, "output": "".join(lines), "wall_s": round(time.time() - t0, 1)}


class VolumeLog:
    """Append lines to /runs/<tag>.log and commit the volume at most every 30 s."""

    def __init__(self, tag: str | None):
        self.f = open(f"/runs/{tag}.log", "w", encoding="utf-8") if tag else None
        self.last = time.time()

    def __call__(self, line: str, force: bool = False) -> None:
        if not self.f:
            return
        self.f.write(line)
        if force or time.time() - self.last > 30:
            self.f.flush()
            runs.commit()
            self.last = time.time()


def job(argv: list[str], files: dict[str, bytes] | None = None, tag: str | None = None) -> dict:
    for name, data in (files or {}).items():
        Path(name).write_bytes(data)
    sink = VolumeLog(tag)
    sink("ARGV " + json.dumps(argv) + "\n")
    probe = stream(["python", "-c", PROBE], sink)
    run = stream(["python", *argv], sink)
    sink(f"RETURNCODE {run['returncode']} WALL {run['wall_s']}\n", force=True)
    out = {"returncode": run["returncode"], "output": probe["output"] + run["output"], "wall_s": run["wall_s"]}
    for name in ("/tmp/masks.npz",):
        if Path(name).exists() and not files:
            out["masks"] = Path(name).read_bytes()
    return out


GPU_KW = dict(gpu="H100", retries=0, timeout=90 * 60, volumes={"/runs": runs})


@app.function(image=paddle_image, **GPU_KW)
def paddle_job(argv: list[str], files: dict[str, bytes] | None = None, tag: str | None = None) -> dict:
    return job(argv, files, tag)


@app.function(image=torch_image, **GPU_KW)
def torch_job(argv: list[str], files: dict[str, bytes] | None = None, tag: str | None = None) -> dict:
    return job(argv, files, tag)


@app.function(image=magi_image, **GPU_KW)
def magi_job(argv: list[str], files: dict[str, bytes] | None = None, tag: str | None = None) -> dict:
    return job(argv, files, tag)


METHODS = {
    "flashmask3": (paddle_job, ["fm_bench.py", "bench", "--method", "flashmask3"]),
    "flashmask": (paddle_job, ["fm_bench.py", "bench", "--method", "flashmask"]),
    # FlashMask-3 kernel on Full and Causal with explicit no-op bounds (Tables 6 and 7).
    "flashmask3_explicit": (paddle_job, ["fm_bench.py", "bench", "--method", "flashmask3_explicit"]),
    "flex": (torch_job, ["torch_bench.py", "bench", "--method", "flex"]),
    "fa3": (torch_job, ["torch_bench.py", "bench", "--method", "fa3"]),
    "magi": (magi_job, ["magi_bench.py", "bench"]),
    # Supplementary, not judged: the three masks where the harness disables the forward
    # atomic reduction, measured with it on (the 4K check found wrong outputs for two).
    "magi_atomic": (magi_job, ["magi_bench.py", "bench", "--atomic-reduction", "--masks",
                               "Share Question Mask", "Global Sliding Window", "Random Eviction Mask"]),
}


def save_log(name: str, text: str) -> Path:
    d = ROOT / "logs" / "h100"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.log"
    p.write_text(text, encoding="utf-8")
    return p


def save_result(method: str, argv: list[str], payload: dict) -> Path:
    meta = next((json.loads(l[5:]) for l in payload["output"].splitlines() if l.startswith("META ")), {})
    cells = [json.loads(l[5:]) for l in payload["output"].splitlines() if l.startswith("CELL ")]
    meta.update({"method": method, "argv": argv, "returncode": payload["returncode"], "wall_s": payload["wall_s"],
                 "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    d = ROOT / "results" / "nvidia_h100_80gb_hbm3"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{method}.json"
    p.write_text(json.dumps({"meta": meta, "cells": cells}, indent=1) + "\n", encoding="utf-8")
    return p


@app.local_entrypoint()
def main(stage: str = "smoke", methods: str = "flashmask3,flashmask,flex,fa3,magi", seqs: str = "8K,32K,128K",
         samples: int = 0, extra: str = "", timeout_min: int = 90,
         checks: str = "flashmask,torch,magi", tags: str = "") -> None:
    method_list = [m for m in methods.split(",") if m]
    seq_list = seqs.split(",")
    if stage == "check":
        exp = paddle_job.remote(["fm_bench.py", "export-masks", "--out", "/tmp/masks.npz", "--samples", "1"])
        save_log("check_export_masks", exp["output"])
        files = {"/tmp/masks.npz": exp["masks"]}
        jobs = {
            "flashmask": lambda: paddle_job.spawn(["fm_bench.py", "correctness"]),
            "torch": lambda: torch_job.spawn(["torch_bench.py", "correctness", "--masks", "/tmp/masks.npz"], files),
            "magi": lambda: magi_job.spawn(["magi_bench.py", "correctness", "--masks", "/tmp/masks.npz"], files),
        }
        calls = {f"check_{k}": jobs[k]() for k in checks.split(",")}
        for name, call in calls.items():
            try:
                res = call.get()
                print(f"{name}: returncode {res['returncode']} -> {save_log(name, res['output'])}")
            except Exception as e:  # noqa: BLE001
                print(f"{name}: failed: {e}")
                save_log(name, f"FAILED: {e}\n")
        return
    if stage == "fetch":
        # Collect runs that outlived the local client: --tags bench_flex_20261208T0300,...
        for tag in tags.split(","):
            text = b"".join(runs.read_file(f"{tag}.log")).decode("utf-8")
            lines = text.splitlines()
            argv = json.loads(lines[0][5:])
            end = [l for l in lines if l.startswith("RETURNCODE ")]
            if not end:
                print(f"{tag}: still running ({sum(l.startswith('CELL ') for l in lines)} cells so far)")
                continue
            rc, wall = int(end[-1].split()[1]), float(end[-1].split()[3])
            method = tag.split("_", 1)[1].rsplit("_", 1)[0]
            payload = {"returncode": rc, "wall_s": wall, "output": "\n".join(lines[1:-1]) + "\n"}
            print(f"{tag}: returncode {rc} -> {save_log(tag.rsplit('_', 1)[0], payload['output'])}")
            print(f"  -> {save_result(method, argv, payload)}")
        return
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    calls = {}
    for m in method_list:
        fn, argv = METHODS[m]
        argv = argv + ["--seqs", *seq_list]
        if stage == "smoke":
            argv += ["--samples", "1", "--warmup", "1", "--repeat", "3"]
        elif samples:
            argv += ["--samples", str(samples)]
        argv += extra.split() if extra else []
        tag = f"{stage}_{m}_{stamp}"
        print(f"{m}: volume log tag {tag}")
        calls[m] = (argv, fn.with_options(timeout=timeout_min * 60).spawn(argv, None, tag))
    for m, (argv, call) in calls.items():
        try:
            res = call.get()
        except Exception as e:  # noqa: BLE001 - keep the other methods' results
            print(f"{m}: failed: {e}")
            save_log(f"{stage}_{m}", f"FAILED: {e}\n")
            continue
        log = save_log(f"{stage}_{m}", res["output"])
        print(f"{m}: returncode {res['returncode']}, {res['wall_s']} s -> {log}")
        if stage == "bench":
            print(f"  -> {save_result(m, argv, res)}")
