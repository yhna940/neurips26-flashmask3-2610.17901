#!/usr/bin/env python3
"""FlashMask-3 and FlashMask (PaddlePaddle 3.4.0) through the authors' harness.

Runs inside the PaddlePaddle image (scripts/run_on_modal.py). It imports the harness's
`benchmark_flashmask.py` (fetched at the pinned commit into `$TEST_FLASHMASK_DIR`) and calls its own `test_mask` and
mask generators with the cases of its `main()` (D = 128, H = 32, B = 128K / S). Two
things are swapped in, neither of which changes a number:

- `do_bench` -> `common.Recorder` (10 warm-up, mean of 50 CUDA-event-timed iterations,
  which is what the harness's own do_bench does) so the raw times are kept;
- `flashmask_block_sparsity` -> `fast_sparsity.flashmask_block_sparsity`, a vectorized
  copy checked for equality by `scripts/test_fast_sparsity.py`.

Methods: `flashmask3` sets FLAGS_flash_attn_version=3 (libflashmaskv2.so, the Hopper
kernel; with no mask, Full and Causal go to FA3), `flashmask` sets it to 2 (the original
FA2-based FlashMask in libflashattn.so). Both use backend 'cpp', i.e.
paddle.nn.functional.flash_attention.flashmask_attention.

Usage (inside the image):
    python fm_bench.py bench --method flashmask3 --seqs 8K 32K 128K
    python fm_bench.py export-masks --out masks.npz      # 4K masks for the cross-check
    python fm_bench.py correctness                       # outputs vs an fp32 reference
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = Path(os.environ.get("TEST_FLASHMASK_DIR", HERE.parent / "third_party" / "test_flashmask"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(VENDOR))

import numpy as np  # noqa: E402
import paddle  # noqa: E402

import common  # noqa: E402
import fast_sparsity  # noqa: E402

os.chdir(VENDOR)  # the harness opens kernel_test_seq_info.txt relative to the cwd
import benchmark_flashmask as bm  # noqa: E402

FLAG = {"flashmask3": 3, "flashmask": 2, "flashmask3_explicit": 3}

# With no startend tensor, Paddle sends Full and Causal to FA3 (the paper's Figure 5 says so).
# Tables 6 and 7 compare the FlashMask-3 kernel itself on these masks, so the
# `flashmask3_explicit` method passes bounds that mask nothing and runs the FM3 kernel.
def explicit_full(B, S, H, D):
    lts = paddle.full([B, 1, S, 1], S, dtype="int32")   # rows >= S masked below: none
    ute = paddle.zeros([B, 1, S, 1], dtype="int32")      # rows < 0 masked above: none
    return paddle.concat([lts, ute], axis=-1), False


def explicit_causal(B, S, H, D):
    return paddle.full([B, 1, S, 1], S, dtype="int32"), True


def generators(case: common.Case) -> dict:
    """mask name -> generate_mask_fn, exactly as in the harness's main() (D = 128)."""
    S = case.seq_len
    docs = lambda: copy.deepcopy(case.doc_seq_lens)  # noqa: E731 - generators mutate their list
    return {
        "Full": partial(bm.generate_none_mask, causal=False),
        "Causal": partial(bm.generate_none_mask, causal=True),
        "Sliding Window": partial(bm.generate_sliding_window_mask, window_size=int(S * 0.0625)),
        "Global Sliding Window": partial(bm.generate_global_sliding_window_mask, global_token=16,
                                         window_size=(int(S * 0.0625), int(S * 0.0625))),
        "Causal Document Mask": lambda *a: bm.generate_causal_document_mask(*a, doc_seq_lens=docs()),
        "Document Mask": lambda *a: bm.generate_document_mask(*a, doc_seq_lens=docs()),
        "Share Question Mask": lambda *a: bm.generate_share_question_mask(*a, doc_seq_lens=copy.deepcopy(case.share_qa_docs)),
        "Causal Blockwise Mask": lambda *a: bm.generate_causal_blockwise_mask(*a, doc_seq_lens=docs()),
        "Prefix LM Document Mask": lambda *a: bm.generate_prefix_lm_document_mask(*a, doc_seq_lens=copy.deepcopy(case.prefix_doc_seq_lens)),
        "Prefix LM Causal Mask": partial(bm.generate_prefix_lm_causal_mask, prefix_length=int(S * 0.5)),
        "QK-sparse Mask": partial(bm.generate_qk_sparse_mask, maskout_pair=copy.deepcopy(case.maskout_pair)),
        "Random Eviction Mask": partial(bm.generate_random_eviction_mask, start_row=S // 2),
    }


def cmd_bench(args) -> int:
    paddle.set_flags({"FLAGS_flash_attn_version": FLAG[args.method]})
    rec = common.Recorder(paddle.device.synchronize, paddle.device.Event, args.warmup, args.repeat)
    bm.do_bench = rec
    bm.flashmask_block_sparsity = fast_sparsity.flashmask_block_sparsity
    np.random.seed(0)
    cases = common.make_cases(VENDOR / "kernel_test_seq_info.txt", args.seqs, args.samples, bm.split_sequence)
    D, H = common.HEAD_DIM, common.HEADS
    for case in cases:
        B = common.batch_for(case.seq_len)
        gens = generators(case)
        if args.method == "flashmask3_explicit":
            gens = {"Full": explicit_full, "Causal": explicit_causal}
        for mask in [m for m in common.masks_for(case, args.masks) if m in gens]:
            cell = common.Cell(args.method, case.seq_len, mask, case.sample, B)

            def body():
                rec.calls.clear()
                out = bm.test_mask(generate_mask_fn=gens[mask], B=B, S=case.seq_len, SKV=case.seq_len,
                                   H=H, HKV=H, D=D, DV=D, dtype="bf16", backend="cpp", kv_mode="split")
                sparsity = out[-1]
                fwd, bwd = rec.calls
                return 1.0 - sparsity, fwd, bwd

            common.run_cell(cell, body, on_oom=lambda: paddle.device.cuda.empty_cache())
            paddle.device.cuda.empty_cache()
    return 0


def cmd_export_masks(args) -> int:
    """Startend tensors of every mask at S = 4K, B = 1, for the cross-method check."""
    np.random.seed(0)
    out = {}
    for case in common.make_cases(VENDOR / "kernel_test_seq_info.txt", ["4K"], args.samples, bm.split_sequence):
        for mask, gen in generators(case).items():
            if mask in common.S_ONLY and case.sample:
                continue
            se, causal = gen(1, case.seq_len, 1, common.HEAD_DIM)
            key = f"{mask}|{case.sample}"
            out[key + "|causal"] = np.array(bool(causal))
            if se is not None:
                out[key + "|startend"] = se.numpy()
    np.savez_compressed(args.out, **out)
    print(f"wrote {len(out)} arrays to {args.out}")
    return 0


def reference(q, k, v, dense):
    """fp32 attention with a dense boolean mask; rows with no allowed key give 0."""
    qf, kf, vf = (x.astype("float32").transpose([0, 2, 1, 3]) for x in (q, k, v))
    s = paddle.matmul(qf, kf, transpose_y=True) / (q.shape[-1] ** 0.5)
    m = paddle.to_tensor(dense)
    s = paddle.where(m, s, paddle.full_like(s, -float("inf")))
    p = paddle.nn.functional.softmax(s, axis=-1)
    p = paddle.where(m.any(axis=-1, keepdim=True), p, paddle.zeros_like(p))
    return paddle.matmul(p, vf).transpose([0, 2, 1, 3])


def cmd_correctness(args) -> int:
    """Forward output of both kernels against an fp32 reference, S = 4K, B = 1, H = 4."""
    from paddle.nn.functional.flash_attention import flashmask_attention

    np.random.seed(0)
    case = common.make_cases(VENDOR / "kernel_test_seq_info.txt", ["4K"], 1, bm.split_sequence)[0]
    S, H, D = case.seq_len, 4, common.HEAD_DIM
    paddle.seed(0)
    q, k, v = (paddle.randn([1, S, H, D], dtype="bfloat16") for _ in range(3))
    worst = 0.0
    for mask, gen in generators(case).items():
        se, causal = gen(1, S, H, D)
        dense = common.startend_to_dense(None if se is None else se.numpy(), S, causal)
        ref = reference(q, k, v, dense)
        for method, flag in FLAG.items():
            paddle.set_flags({"FLAGS_flash_attn_version": flag})
            out, _ = flashmask_attention(q, k, v, startend_row_indices=se, causal=causal, return_softmax_lse=True)
            err = float((out.astype("float32") - ref).abs().max())
            worst = max(worst, err)
            print(f"CHECK {method:10s} {mask:24s} max_abs_err={err:.4f}", flush=True)
    print(f"CHECK worst max_abs_err={worst:.4f} (bf16 inputs; < 0.05 expected)")
    return 0 if worst < 0.05 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--method", choices=sorted(FLAG), required=True)
    b.add_argument("--seqs", nargs="+", default=["8K", "32K", "128K"])
    b.add_argument("--samples", type=int, default=None, help="document samples per S (default: all)")
    b.add_argument("--masks", nargs="+", default=common.MASKS)
    b.add_argument("--warmup", type=int, default=common.WARMUP)
    b.add_argument("--repeat", type=int, default=common.REPEAT)
    e = sub.add_parser("export-masks")
    e.add_argument("--out", required=True)
    e.add_argument("--samples", type=int, default=1)
    sub.add_parser("correctness")
    args = ap.parse_args()
    paddle.set_device("gpu")
    return {"bench": cmd_bench, "export-masks": cmd_export_masks, "correctness": cmd_correctness}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
