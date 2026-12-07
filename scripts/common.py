"""Shared pieces of the benchmark drivers: timing, case list, cell records.

Pure Python + NumPy, so the PaddlePaddle image, the PyTorch 2.8 image, and the
MagiAttention image can all import it.

Timing follows the paper (Appendix D.1.1): 10 warm-up iterations, then the mean of 50
timed iterations measured with CUDA events, Python GC disabled while timing (as the
authors' FlashMask harness does). The authors' FlexAttention and MagiAttention scripts
call `triton.testing.do_bench` instead; we replace it with this function so every method
is timed the same way, and record the raw per-iteration times.
"""

from __future__ import annotations

import ast
import gc
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

WARMUP = 10
REPEAT = 50
HEAD_DIM = 128
HEADS = 32                       # H = 4096 // D in every harness, 32 for D = 128
SEQ_TOKENS = {"4K": 4096, "8K": 8192, "32K": 32768, "64K": 65536, "128K": 131072}

# The 12 masks of Figure 5, keyed by the names the harnesses use.
MASKS = [
    "Full", "Causal", "Sliding Window", "Global Sliding Window", "Causal Document Mask",
    "Document Mask", "Share Question Mask", "Causal Blockwise Mask", "Prefix LM Document Mask",
    "Prefix LM Causal Mask", "QK-sparse Mask", "Random Eviction Mask",
]
# Masks that are a function of S only: identical across the document samples of one S,
# so they are measured on the first sample only (the harness's --dedup_static_masks).
S_ONLY = {"Full", "Causal", "Sliding Window", "Global Sliding Window", "Prefix LM Causal Mask",
          "Random Eviction Mask"}
FA3_MASKS = ["Full", "Causal", "Sliding Window", "Causal Document Mask", "Document Mask"]


def batch_for(seq_len: int) -> int:
    """B = max(floor(128K / S), 1), Eq. (7)."""
    return max(128 * 1024 // seq_len, 1)


def cal_flops(B: int, H: int, S: int, D: int, mode: str) -> float:
    """Eqs. (8)-(10) without the density factor: 4 * eta * B * H * S^2 * D."""
    f = 4.0 * B * S * S * H * D
    return {"fwd": f, "bwd": 2.5 * f, "fwd_bwd": 3.5 * f}[mode]


@dataclass
class Case:
    seq_len: int
    sample: int                     # index of the document sample inside this S block
    doc_seq_lens: list[int]         # document lengths
    prefix_doc_seq_lens: list[tuple[int, int]]  # (prefix length, document length) pairs
    maskout_pair: list[tuple[int, int]]
    share_qa_docs: list[list[int]]  # question/answer split of every document


def read_samples(path: Path) -> dict[int, list[tuple[list, list]]]:
    """kernel_test_seq_info.txt -> {S: [(prefix_doc_seq_lens, qksparse_flags), ...]}.

    Same parsing as the harness's main(), with ast.literal_eval instead of eval.
    """
    out: dict[int, list] = {}
    total = 0
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if "Total length" in line:
            total = int(line.split(":")[1].split(",")[0].strip())
            out.setdefault(total, [])
        else:
            docs = ast.literal_eval(line.split(":")[-1].split("#")[0].strip())
            flags = ast.literal_eval(line.split(":")[-1].split("#")[1].strip())
            out[total].append((docs, flags))
    return out


def make_cases(seq_info: Path, seqs: list[str], samples: int | None, split_sequence: Callable) -> list[Case]:
    """The cases of the harness's main() for the given S values.

    `split_sequence` is the harness's own random question/answer splitter; every driver
    seeds `random` the same way before calling it, so all methods see the same
    Share Question layouts.
    """
    table = read_samples(seq_info)
    cases = []
    for label in seqs:
        S = SEQ_TOKENS[label]
        for idx, (prefix_docs, flags) in enumerate(table[S][: samples or None]):
            doc_seq_lens = [x[1] for x in prefix_docs]
            if sum(flags) == 0:
                maskout_pair = [(1024, 538), (2358, 1700)]
            else:
                maskout_pair, offset = [], 0
                for is_maskout, doc_seq in zip(flags, doc_seq_lens):
                    if is_maskout:
                        maskout_pair.append((offset, doc_seq))
                    offset += doc_seq
            random.seed(1000003 * S + idx)
            share_qa_docs = [split_sequence(d) for d in doc_seq_lens]
            cases.append(Case(S, idx, doc_seq_lens, [tuple(x) for x in prefix_docs], maskout_pair, share_qa_docs))
    return cases


def masks_for(case: Case, masks: list[str]) -> list[str]:
    return [m for m in masks if case.sample == 0 or m not in S_ONLY]


def bench(fn: Callable[[], object], sync: Callable[[], None], event_cls, warmup: int = WARMUP,
          repeat: int = REPEAT) -> list[float]:
    """Run fn warmup times, then time `repeat` calls with CUDA events; return ms per call."""
    for _ in range(warmup):
        fn()
    sync()
    starts = [event_cls(enable_timing=True) for _ in range(repeat)]
    ends = [event_cls(enable_timing=True) for _ in range(repeat)]
    gc.collect()
    gc.disable()
    try:
        for i in range(repeat):
            starts[i].record()
            fn()
            ends[i].record()
        sync()
    finally:
        gc.enable()
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


class Recorder:
    """Stand-in for a harness's do_bench: times with `bench` and keeps the raw times."""

    def __init__(self, sync, event_cls, warmup: int = WARMUP, repeat: int = REPEAT):
        self.sync, self.event_cls, self.warmup, self.repeat = sync, event_cls, warmup, repeat
        self.calls: list[list[float]] = []

    def __call__(self, fn, *args, **kwargs) -> float:
        times = bench(fn, self.sync, self.event_cls, self.warmup, self.repeat)
        self.calls.append(times)
        return statistics.mean(times)


@dataclass
class Cell:
    method: str
    seq_len: int
    mask: str
    sample: int
    batch: int
    heads: int = HEADS
    head_dim: int = HEAD_DIM
    status: str = "ok"
    density: float = float("nan")
    fwd_ms: float = float("nan")
    bwd_ms: float = float("nan")
    fwd_tflops: float = float("nan")
    bwd_tflops: float = float("nan")
    total_tflops: float = float("nan")
    fwd_times_ms: list[float] = field(default_factory=list)
    bwd_times_ms: list[float] = field(default_factory=list)
    wall_s: float = float("nan")
    error: str = ""

    def finish(self, density: float, fwd_times: list[float], bwd_times: list[float]) -> "Cell":
        self.density = density
        self.fwd_times_ms, self.bwd_times_ms = [round(t, 5) for t in fwd_times], [round(t, 5) for t in bwd_times]
        self.fwd_ms, self.bwd_ms = statistics.mean(fwd_times), statistics.mean(bwd_times)
        B, H, S, D = self.batch, self.heads, self.seq_len, self.head_dim
        self.fwd_tflops = density * cal_flops(B, H, S, D, "fwd") / self.fwd_ms / 1e9
        self.bwd_tflops = density * cal_flops(B, H, S, D, "bwd") / self.bwd_ms / 1e9
        self.total_tflops = density * cal_flops(B, H, S, D, "fwd_bwd") / (self.fwd_ms + self.bwd_ms) / 1e9
        return self

    def emit(self) -> str:
        d = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in asdict(self).items()}
        line = "CELL " + json.dumps(d)
        print(line, flush=True)
        return line


def run_cell(cell: Cell, body: Callable[[], tuple[float, list[float], list[float]]], on_oom: Callable[[], None]) -> Cell:
    """Run one measurement; record OOM and other failures as a status instead of crashing."""
    t0 = time.time()
    try:
        density, fwd, bwd = body()
        cell.finish(density, fwd, bwd)
    except Exception as e:  # noqa: BLE001 - every failure becomes a recorded status
        msg = f"{type(e).__name__}: {e}"
        cell.status = "oom" if "out of memory" in msg.lower() or "resourceexhausted" in msg.lower() else "error"
        cell.error = msg[:500]
        on_oom()
    cell.wall_s = round(time.time() - t0, 2)
    cell.emit()
    return cell


def startend_to_dense(startend, seq_q: int, causal: bool):
    """FlashMask column-wise bounds -> dense boolean mask [B, Hm, Sq, Sk] (True = attend).

    Vectorized form of test_util.flashmask_to_densemask from the authors' harness, same
    rules: with causal, column j masks rows [LTS, LTE) (or [LTS, Sq) without LTE) and the
    rows above the diagonal; without causal, it also masks [UTS, UTE) (or [0, UTE)).
    """
    import numpy as np

    if startend is None:
        m = np.ones((1, 1, seq_q, seq_q), dtype=bool)
        return np.tril(m) if causal else m
    se = np.asarray(startend).astype(np.int64)
    B, Hm, Sk, nb = se.shape
    rows = np.arange(seq_q).reshape(1, 1, seq_q, 1)
    has_end = (causal and nb == 2) or ((not causal) and nb == 4)
    lts = se[..., 0][:, :, None, :]
    lte = se[..., 1][:, :, None, :] if has_end else np.full_like(lts, seq_q)
    masked = (rows >= lts) & (rows < lte)
    cols = np.arange(Sk).reshape(1, 1, 1, Sk)
    if causal:
        masked |= rows < np.maximum(0, cols - (Sk - seq_q))
    elif has_end:
        masked |= (rows >= se[..., 2][:, :, None, :]) & (rows < se[..., 3][:, :, None, :])
    else:
        masked |= rows < se[..., 1][:, :, None, :]
    return ~masked
