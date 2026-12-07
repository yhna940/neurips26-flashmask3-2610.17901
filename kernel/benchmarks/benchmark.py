#!/usr/bin/env python3
"""Throughput of the packaged FlashMask-3 kernel on a few of the paper's masks.

Same protocol and FLOP count as the reproduction (10 warm-up, mean of 50 CUDA-event
iterations; FLOPs = block density * 3.5 * 4 * B * H * S^2 * D for forward + backward, with
the FlashMask harness's 128 x 128 tile density from scripts/fast_sparsity.py). Compare the
output with Figure 9 / REPORT.md to see the package runs at the measured speed.

    FLASHMASK3_KERNEL_DIR=kernel python kernel/benchmarks/benchmark.py
"""

from __future__ import annotations

import os
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from fast_sparsity import flashmask_block_sparsity  # noqa: E402


def load():
    from kernels import get_local_kernel
    path = os.environ.get("FLASHMASK3_KERNEL_DIR")
    if not path:
        from huggingface_hub import snapshot_download
        path = snapshot_download("yhna/flashmask3-kernel")
    return get_local_kernel(Path(path))


def bench(fn, warmup=10, repeat=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(repeat)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    return statistics.mean(s.elapsed_time(e) for s, e in ev)


def main() -> int:
    fm3 = load()
    H, D = 32, 128
    print(f"{'S':>7} {'mask':<22} {'density':>8} {'fwd ms':>8} {'bwd ms':>8} {'TFLOPs/s':>9}")
    for S in (8192, 32768):
        B = 128 * 1024 // S
        docs = [S // 3, S // 3, S - 2 * (S // 3)]
        ends = torch.repeat_interleave(torch.cumsum(torch.tensor(docs), 0), torch.tensor(docs)).int()
        starts = torch.repeat_interleave(torch.cumsum(torch.tensor(docs), 0) - torch.tensor(docs), torch.tensor(docs)).int()
        masks = {
            "causal (explicit LTS=S)": (torch.full((S,), S, dtype=torch.int32).view(1, 1, S, 1), True),
            "causal document": (ends.view(1, 1, S, 1), True),
            "document": (torch.stack([ends, starts], -1).view(1, 1, S, 2), False),
        }
        for name, (se, causal) in masks.items():
            se = se.expand(B, -1, -1, -1).contiguous()
            density = 1.0 - flashmask_block_sparsity(causal, se.numpy(), B, H, H, S, S)
            se = se.cuda()
            q, k, v = (torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
            out, lse = fm3.fwd(q, k, v, se, causal=causal)
            g = torch.randn_like(out)
            f = bench(lambda: fm3.fwd(q, k, v, se, causal=causal))
            b = bench(lambda: fm3.bwd(g, q, k, v, out, lse, se, causal=causal))
            tf = density * 3.5 * 4 * B * H * S * S * D / ((f + b) * 1e9)
            print(f"{S:>7} {name:<22} {density:>8.3f} {f:>8.2f} {b:>8.2f} {tf:>9.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
