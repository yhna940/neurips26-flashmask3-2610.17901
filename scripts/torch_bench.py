#!/usr/bin/env python3
"""FlexAttention (PyTorch 2.8) through the authors' harness, and FlashAttention-3 for Table 6.

Runs inside the PyTorch image (scripts/run_on_modal.py).

FlexAttention: imports the harness's `benchmark_flexattention.py` (fetched into
`$TEST_FLASHMASK_DIR`) and calls its `test_mask` and mask generators with the cases of its `main()` (D = 128,
H = 32, B = 128K / S). Its `do_bench` (triton.testing.do_bench) is replaced by
`common.Recorder`, the paper's protocol (10 warm-up, mean of 50 CUDA-event iterations).

FlashAttention-3: the authors' harness has no FA3 script at the pinned commit, so this
file times FA3 (Hugging Face `kernels-community/flash-attn3`) on the five masks it supports,
with the FlashMask harness's mask definitions: Full and Causal through `flash_attn_func`,
Sliding Window through its `window_size` (left = window - 1, causal), and the two document
masks through `flash_attn_varlen_func` with one sequence per document (causal or not).
FA3 has no block density of its own; REPORT uses FlashMask-3's density for its TFLOPs.

Usage (inside the image):
    python torch_bench.py bench --method flex --seqs 8K 32K 128K
    python torch_bench.py bench --method fa3  --seqs 8K 32K 128K
    python torch_bench.py correctness --masks masks.npz
"""

from __future__ import annotations

import argparse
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

FA3_REPO = "kernels-community/flash-attn3"
FA3_REVISION = "e29f138fc363b396e5d2706c8a5f6fa7d36f41e0"
SEQ_INFO = VENDOR / "kernel_test_seq_info.txt"


def split_sequence_from_flashmask_harness():
    """The question/answer splitter, identical in all three harness scripts."""
    import ast
    src = (VENDOR / "benchmark_flexattention.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "split_sequence")
    ns: dict = {"random": __import__("random")}
    exec(compile(ast.Module([fn], []), "split_sequence", "exec"), ns)  # noqa: S102 - pinned harness code
    return ns["split_sequence"]


# ------------------------------------------------------------------ FlexAttention


def flex_module():
    os.chdir(VENDOR)
    import benchmark_flexattention as bf
    return bf


def flex_mask_mods(bf, case: common.Case, B: int, H: int) -> dict:
    """mask name -> mask_mod (None for Full), exactly as in the harness's main()."""
    import copy
    from attn_gym.masks import causal_mask, generate_sliding_window
    S = case.seq_len
    docs = lambda: copy.deepcopy(case.doc_seq_lens)  # noqa: E731
    return {
        "Full": lambda: None,
        "Causal": lambda: causal_mask,
        "Sliding Window": lambda: generate_sliding_window(window_size=int(S * 0.0625)),
        "Causal Document Mask": lambda: bf.generate_causal_document_mask(doc_seq_lens=docs(), B=B, S=S),
        "Document Mask": lambda: bf.generate_document_mask(doc_seq_lens=docs(), B=B, S=S),
        "Share Question Mask": lambda: bf.generate_share_question_mask(doc_seq_lens=copy.deepcopy(case.share_qa_docs), B=B, S=S),
        "Global Sliding Window": lambda: bf.generate_global_sliding_window_mask(global_token=16, B=B, S=S, window_size=(int(S * 0.0625), int(S * 0.0625))),
        "Causal Blockwise Mask": lambda: bf.generate_causal_blockwise_mask(doc_seq_lens=docs(), B=B, S=S),
        "Prefix LM Document Mask": lambda: bf.generate_prefix_lm_document_mask(doc_seq_lens=copy.deepcopy(case.prefix_doc_seq_lens), B=B, S=S),
        "Prefix LM Causal Mask": lambda: bf.generate_prefix_lm_causal_mask(prefix_length=int(S * 0.5), B=B, S=S),
        "QK-sparse Mask": lambda: bf.generate_qk_sparse_mask(maskout_pair=list(case.maskout_pair), B=B, S=S),
        "Random Eviction Mask": lambda: bf.generate_random_eviction_mask(start_row=S // 2, B=B, S=S, H=H),
    }


def bench_flex(args, rec) -> None:
    bf = flex_module()
    bf.do_bench = rec
    D, H = common.HEAD_DIM, common.HEADS
    for case in common.make_cases(SEQ_INFO, args.seqs, args.samples, bf.split_sequence):
        B = common.batch_for(case.seq_len)
        mods = flex_mask_mods(bf, case, B, H)
        for mask in common.masks_for(case, args.masks):
            cell = common.Cell("flex", case.seq_len, mask, case.sample, B)

            def body():
                rec.calls.clear()
                out = bf.test_mask(mask_mod=mods[mask](), B=B, H=H, S=case.seq_len, D=D, dtype="bf16")
                fwd, bwd = rec.calls
                return 1.0 - out[-1], fwd, bwd

            common.run_cell(cell, body, on_oom=torch.cuda.empty_cache)
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ FlashAttention-3


FA3_LOCAL = Path(os.environ.get("FA3_DIR", "/opt/flash-attn3"))


def fa3_module():
    """FA3 from the torch28-cxx11-cu128 build of kernels-community/flash-attn3 at
    FA3_REVISION, downloaded into the image (scripts/run_on_modal.py).

    That build predates the metadata format `kernels` 0.19 reads, so the variant folder
    (itself a Python package around one .so) is imported directly."""
    import importlib.util
    variant = FA3_LOCAL / "build" / "torch28-cxx11-cu128-x86_64-linux"
    spec = importlib.util.spec_from_file_location("flash_attn3_torch28", variant / "__init__.py",
                                                  submodule_search_locations=[str(variant)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def doc_lengths(case: common.Case) -> list[int]:
    """Document lengths with the padding the FlashMask generators add to the last one."""
    lens = list(case.doc_seq_lens)
    lens[-1] += case.seq_len - sum(lens)
    return lens


def fa3_call(fa3, mask: str, case: common.Case, B: int, q, k, v):
    """Return a zero-argument callable running FA3 for `mask`; q, k, v are [B, S, H, D]."""
    S = case.seq_len
    first = lambda o: o[0] if isinstance(o, tuple) else o  # noqa: E731 - some builds return (out, lse)
    if mask in ("Full", "Causal"):
        return lambda: first(fa3.flash_attn_func(q, k, v, causal=(mask == "Causal")))
    if mask == "Sliding Window":
        w = int(S * 0.0625)
        return lambda: first(fa3.flash_attn_func(q, k, v, causal=True, window_size=(w - 1, 0)))
    lens = doc_lengths(case) * B
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=q.device)
    mx = max(lens)
    qf, kf, vf = (x.reshape(B * S, x.shape[2], x.shape[3]) for x in (q, k, v))
    causal = mask == "Causal Document Mask"
    return lambda: first(fa3.flash_attn_varlen_func(qf, kf, vf, cu, cu, mx, mx, causal=causal))


def bench_fa3(args, rec) -> None:
    fa3 = fa3_module()
    D, H = common.HEAD_DIM, common.HEADS
    masks = [m for m in args.masks if m in common.FA3_MASKS]
    for case in common.make_cases(SEQ_INFO, args.seqs, args.samples, split_sequence_from_flashmask_harness()):
        B = common.batch_for(case.seq_len)
        for mask in common.masks_for(case, masks):
            cell = common.Cell("fa3", case.seq_len, mask, case.sample, B)

            def body():
                q, k, v = (torch.randn(B, case.seq_len, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
                fn = fa3_call(fa3, mask, case, B, q, k, v)
                fwd = common.bench(fn, torch.cuda.synchronize, torch.cuda.Event, args.warmup, args.repeat)
                out = fn()
                g = torch.randn_like(out)
                bwd = common.bench(lambda: out.backward(g, retain_graph=True), torch.cuda.synchronize,
                                   torch.cuda.Event, args.warmup, args.repeat)
                return float("nan"), fwd, bwd

            common.run_cell(cell, body, on_oom=torch.cuda.empty_cache)
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ correctness


def reference(q, k, v, dense: np.ndarray):
    """fp32 attention, q/k/v [B, S, H, D], dense [*, *, S, S] (True = attend); empty rows -> 0."""
    qf, kf, vf = (x.float().transpose(1, 2) for x in (q, k, v))
    s = qf @ kf.transpose(-1, -2) / (q.shape[-1] ** 0.5)
    m = torch.as_tensor(dense, device=q.device)
    s = s.masked_fill(~m, float("-inf"))
    p = torch.softmax(s, dim=-1).nan_to_num(0.0)
    return (p @ vf).transpose(1, 2)


def load_masks(path: str) -> dict:
    z = np.load(path)
    out = {}
    for key in z.files:
        mask, sample, kind = key.split("|")
        out.setdefault((mask, int(sample)), {})[kind] = z[key]
    return {k: common.startend_to_dense(v.get("startend"), common.SEQ_TOKENS["4K"], bool(v["causal"])) for k, v in out.items()}


def cmd_correctness(args) -> int:
    """Flex and FA3 at S = 4K, B = 1, H = 4: their own masks against the FlashMask masks
    (element agreement) and their outputs against an fp32 reference on the FlashMask mask."""
    from torch.nn.attention.flex_attention import create_mask
    dense = load_masks(args.masks)
    bf = flex_module()
    fa3 = fa3_module()
    case = common.make_cases(SEQ_INFO, ["4K"], 1, bf.split_sequence)[0]
    S, H, D = case.seq_len, 4, common.HEAD_DIM
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, S, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    mods = flex_mask_mods(bf, case, 1, H)
    worst = {}
    for mask in common.MASKS:
        want = dense[(mask, 0)]
        ref = reference(q, k, v, want)
        mod = mods[mask]()
        got = np.ones_like(want) if mod is None else create_mask(mod, 1, 1, S, S, device="cuda").cpu().numpy()
        agree = float((got == want).mean())
        flex_dense = torch.nn.attention.flex_attention.flex_attention
        # The harness builds the block mask for one head (B = H = 1) and broadcasts it.
        bm = None if mod is None else bf.create_block_mask(mod, 1, 1, S, S, device="cuda")
        out = flex_dense(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), block_mask=bm).transpose(1, 2)
        got_heads = got if mod is None else create_mask(mod, 1, H, S, S, device="cuda").cpu().numpy()
        ref_own = reference(q, k, v, got_heads)
        err_own = float((out.float() - ref_own).abs().max())
        err_fm = float((out.float() - ref).abs().max())
        extra = ""
        if mod is not None and not (got_heads == got_heads[:, :1]).all():
            # The mask differs per head: also build the block mask for every head.
            bmh = bf.create_block_mask(mod, 1, H, S, S, device="cuda")
            outh = flex_dense(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), block_mask=bmh).transpose(1, 2)
            extra = f" err_vs_own_mask_with_per_head_block_mask={float((outh.float() - ref_own).abs().max()):.4f}"
        print(f"CHECK flex  {mask:24s} mask_agreement={agree:.6f} err_vs_own_mask={err_own:.4f} err_vs_flashmask_mask={err_fm:.4f}{extra}", flush=True)
        worst["flex"] = max(worst.get("flex", 0.0), err_own)
        if mask in common.FA3_MASKS:
            out = fa3_call(fa3, mask, case, 1, q, k, v)()
            out = out.reshape(1, S, H, D)
            err = float((out.float() - ref).abs().max())
            print(f"CHECK fa3   {mask:24s} err_vs_flashmask_mask={err:.4f}", flush=True)
            worst["fa3"] = max(worst.get("fa3", 0.0), err)
    print(f"CHECK worst {worst} (bf16 inputs; < 0.05 expected)")
    return 0 if all(x < 0.05 for x in worst.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--method", choices=["flex", "fa3"], required=True)
    b.add_argument("--seqs", nargs="+", default=["8K", "32K", "128K"])
    b.add_argument("--samples", type=int, default=None)
    b.add_argument("--masks", nargs="+", default=common.MASKS)
    b.add_argument("--warmup", type=int, default=common.WARMUP)
    b.add_argument("--repeat", type=int, default=common.REPEAT)
    c = sub.add_parser("correctness")
    c.add_argument("--masks", required=True)
    args = ap.parse_args()
    if args.cmd == "correctness":
        return cmd_correctness(args)
    rec = common.Recorder(torch.cuda.synchronize, torch.cuda.Event, args.warmup, args.repeat)
    np.random.seed(0)
    (bench_flex if args.method == "flex" else bench_fa3)(args, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
