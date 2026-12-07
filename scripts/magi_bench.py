#!/usr/bin/env python3
"""MagiAttention (commit d97b72) through the authors' harness mask generators.

Runs inside the MagiAttention image (scripts/run_on_modal.py).

The pinned `benchmark_magiattention.py` cannot run as released: its `main()` initializes
a distributed group, reads `kernel_test_dist_seq_info.txt` (not in the repository), and
passes `cp_group` / `cp_mesh` arguments its `test_mask` does not accept. Every commit
of the file has the same `main()`. So this driver keeps the harness's pieces that
define the measurement and replaces only the loop:

- the mask generators (q_ranges, k_ranges, attention type per range) and
  `calculate_sparsity`, imported from the vendored file unchanged;
- the call: `flex_flash_attn_func(q, k, v, q_ranges, k_ranges, attn_type_map,
  disable_fwd_atomic_reduction=...)` with the per-mask flag the harness sets (True for
  Share Question, Global Sliding Window, and Random Eviction);
- the timing: forward, then `out.backward(grad, retain_graph=True)`, as in its test_mask.

Adaptations: (1) the harness fixes B = 1; the paper's protocol is B = 128K / S. MagiAttention
takes packed tokens [B * S, H, D], so a batch is the same ranges repeated B times with an
offset of b * S. Density (calculate_sparsity on one sequence) is unchanged by this.
(2) Range ends are clipped to S (see `clipped`), which only changes Random Eviction.

Usage (inside the image):
    python magi_bench.py bench --seqs 8K 32K 128K
    python magi_bench.py correctness --masks masks.npz
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = Path(os.environ.get("TEST_FLASHMASK_DIR", HERE.parent / "third_party" / "test_flashmask"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(VENDOR))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402

os.chdir(VENDOR)
import benchmark_magiattention as bmg  # noqa: E402

SEQ_INFO = VENDOR / "kernel_test_seq_info.txt"
# Masks for which the harness passes disable_fwd_atomic_reduction=True.
NO_ATOMIC = {"Share Question Mask", "Global Sliding Window", "Random Eviction Mask"}


def mask_ranges(case: common.Case) -> dict:
    """mask name -> (q_ranges, k_ranges, types) builder, as in the harness's main()."""
    S = case.seq_len
    docs = lambda: copy.deepcopy(case.doc_seq_lens)  # noqa: E731
    return {
        "Full": lambda: bmg.generate_full_mask(total_seqlen=S),
        "Causal": lambda: bmg.generate_causal_mask(total_seqlen=S),
        "Sliding Window": lambda: bmg.generate_sliding_window_mask(window_size=int(S * 0.0625), total_seqlen=S),
        "Causal Document Mask": lambda: bmg.generate_causal_document_mask(doc_seq_lens=docs()),
        "Document Mask": lambda: bmg.generate_document_mask(doc_seq_lens=docs()),
        "Share Question Mask": lambda: bmg.generate_share_question_mask(doc_seq_lens=copy.deepcopy(case.share_qa_docs)),
        "Global Sliding Window": lambda: bmg.generate_global_sliding_window_mask(global_token=16, window_size=int(S * 0.0625), total_seqlen=S),
        "Causal Blockwise Mask": lambda: bmg.generate_causal_blockwise_mask(doc_seq_lens=docs()),
        "Prefix LM Document Mask": lambda: bmg.generate_prefix_lm_document_mask(doc_seq_lens=copy.deepcopy(case.prefix_doc_seq_lens)),
        "Prefix LM Causal Mask": lambda: bmg.generate_prefix_lm_causal_mask(seqlen=int(S * 0.5), total_seqlen=S),
        "QK-sparse Mask": lambda: bmg.generate_qk_sparse_mask(maskout_pair=list(case.maskout_pair), total_seqlen=S),
        "Random Eviction Mask": lambda: bmg.generate_random_eviction_mask(start_row=S // 2, total_seqlen=S),
    }


def clipped(ranges, S: int):
    """Clip range ends to S. The harness's Random Eviction generator ends un-evicted
    columns at S + 1 (its `start_rows` default), one row past the sequence; with a batch
    packed into one token axis that row would belong to the next sequence."""
    q, k, t = ranges
    return [[a, min(c, S)] for a, c in q], [[a, min(c, S)] for a, c in k], list(t)


def batched(ranges, B: int, S: int):
    q, k, t = clipped(ranges, S)
    qb = [[a + b * S, c + b * S] for b in range(B) for a, c in q]
    kb = [[a + b * S, c + b * S] for b in range(B) for a, c in k]
    return qb, kb, list(t) * B


def ffa(q, k, v, rng, mask: str, atomic: bool = False):
    """The harness's call. atomic=True keeps the forward atomic reduction on for every
    mask (the supplementary `magi_atomic` method), which overlapping q ranges need."""
    qr, kr, tm = (torch.tensor(x, device="cuda", dtype=torch.int32) for x in rng)
    disable = (mask in NO_ATOMIC) and not atomic
    call = lambda: bmg.ffa_func(q, k, v, qr, kr, tm, disable_fwd_atomic_reduction=disable)  # noqa: E731
    return call


def cmd_bench(args) -> int:
    D, H = common.HEAD_DIM, common.HEADS
    np.random.seed(0)
    for case in common.make_cases(SEQ_INFO, args.seqs, args.samples, bmg.split_sequence):
        S, B = case.seq_len, common.batch_for(case.seq_len)
        builders = mask_ranges(case)
        for mask in common.masks_for(case, args.masks):
            cell = common.Cell("magi_atomic" if args.atomic_reduction else "magi", S, mask, case.sample, B)

            def body():
                one = builders[mask]()
                density = 1.0 - bmg.calculate_sparsity(one[0], one[1], one[2], S, S)
                q, k, v = (torch.randn(B * S, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
                g = torch.randn(B * S, H, D, device="cuda", dtype=torch.bfloat16)
                call = ffa(q, k, v, batched(one, B, S), mask, atomic=args.atomic_reduction)
                # Random Eviction runs at ~8 TFLOPs/s in the paper (over 50x slower); cap it.
                rep = args.slow_repeat if mask == "Random Eviction Mask" else args.repeat
                wu = min(args.warmup, rep)
                fwd = common.bench(call, torch.cuda.synchronize, torch.cuda.Event, wu, rep)
                out, _ = call()
                bwd = common.bench(lambda: out.backward(g, retain_graph=True), torch.cuda.synchronize,
                                   torch.cuda.Event, wu, rep)
                return density, fwd, bwd

            common.run_cell(cell, body, on_oom=torch.cuda.empty_cache)
            torch.cuda.empty_cache()
    return 0


def ranges_to_dense(rng, S: int) -> np.ndarray:
    """MagiAttention ranges -> dense [1, 1, S, S]. Types: 0 full, 1 causal (bottom-right
    aligned), 2 inverse causal (top-left aligned), 3 bidirectional causal (both)."""
    m = np.zeros((S, S), dtype=bool)
    for (qs, qe), (ks, ke), t in zip(*clipped(rng, S)):
        if qe <= qs or ke <= ks:
            continue
        i = np.arange(qs, qe).reshape(-1, 1) - qs
        j = np.arange(ks, ke).reshape(1, -1) - ks
        lq, lk = qe - qs, ke - ks
        allow = np.ones((lq, lk), dtype=bool)
        if int(t) in (1, 3):
            allow &= j <= i + (lk - lq)
        if int(t) in (2, 3):
            allow &= j >= i
        m[qs:qe, ks:ke] |= allow
    return m[None, None]


def cmd_correctness(args) -> int:
    from torch_bench import load_masks, reference
    dense = load_masks(args.masks)
    np.random.seed(0)
    case = common.make_cases(SEQ_INFO, ["4K"], 1, bmg.split_sequence)[0]
    S, H, D = case.seq_len, 4, common.HEAD_DIM
    torch.manual_seed(0)
    q, k, v = (torch.randn(S, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    worst = 0.0
    for mask, build in mask_ranges(case).items():
        rng = clipped(build(), S)
        got = ranges_to_dense(rng, S)
        want = dense[(mask, 0)]
        agree = float((got == want).mean())
        q4, k4, v4 = (x[None] for x in (q, k, v))
        ref_own, ref_fm = reference(q4, k4, v4, got), reference(q4, k4, v4, want)
        out, _ = ffa(q, k, v, rng, mask)()
        err_own = float((out[None].float() - ref_own).abs().max())
        err_fm = float((out[None].float() - ref_fm).abs().max())
        extra = ""
        if mask in NO_ATOMIC:
            # The harness passes disable_fwd_atomic_reduction=True here; also run without it.
            qr, kr, tm = (torch.tensor(x, device="cuda", dtype=torch.int32) for x in rng)
            out2, _ = bmg.ffa_func(q, k, v, qr, kr, tm, disable_fwd_atomic_reduction=False)
            extra = f" err_vs_own_mask_with_atomic_reduction={float((out2[None].float() - ref_own).abs().max()):.4f}"
        print(f"CHECK magi  {mask:24s} mask_agreement={agree:.6f} err_vs_own_mask={err_own:.4f} err_vs_flashmask_mask={err_fm:.4f}{extra}", flush=True)
        worst = max(worst, err_own)
    print(f"CHECK worst {worst:.4f} (bf16 inputs; < 0.05 expected)")
    return 0 if worst < 0.05 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--seqs", nargs="+", default=["8K", "32K", "128K"])
    b.add_argument("--samples", type=int, default=None)
    b.add_argument("--masks", nargs="+", default=common.MASKS)
    b.add_argument("--warmup", type=int, default=common.WARMUP)
    b.add_argument("--repeat", type=int, default=common.REPEAT)
    b.add_argument("--slow-repeat", type=int, default=3, help="iterations for Random Eviction")
    b.add_argument("--atomic-reduction", action="store_true",
                   help="supplementary: keep the forward atomic reduction on (method magi_atomic)")
    c = sub.add_parser("correctness")
    c.add_argument("--masks", required=True)
    args = ap.parse_args()
    return cmd_bench(args) if args.cmd == "bench" else cmd_correctness(args)


if __name__ == "__main__":
    sys.exit(main())
