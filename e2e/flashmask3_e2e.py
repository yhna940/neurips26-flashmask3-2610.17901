#!/usr/bin/env python3
"""End-to-end effect of FlashMask-3 (yhna/flashmask3-kernel) in packed long-context training.

Model: a Qwen3-1.7B-shaped decoder written here (28 layers, d=2048, 16 query / 8 KV heads,
head dim 128, SwiGLU 6144, QK-norm, RoPE theta 1e6, vocab 151,936, tied embeddings), random
init, bf16 weights, fused AdamW. Only the attention call changes between arms.

Workload A, document packing: FineWeb-Edu documents (sample-10BT, real token ids from the
Qwen3 tokenizer) packed into sequences of S tokens, causal attention inside each document,
positions reset per document. 64K tokens per optimizer step (8 x 8K or 2 x 32K).
  fm3         FlashMask-3, column-wise bounds LTS = end of the key's document
  fa3_varlen  FlashAttention-3 varlen (kernels-community/flash-attn3) with cu_seqlens
  flex        torch.compile(flex_attention) with a document-causal BlockMask
  fa3_causal  FA3 plain causal over the whole packed sequence (ignores document boundaries,
              so not equivalent; shown only as the cost of not masking)

Workload B, shared-prompt RL batch (GRPO-style): each group is one prompt followed by G=8
completions; a completion sees the prompt and itself. fm3 and flex express this mask
directly on the packed group. Varlen attention cannot, so fa3_varlen gets the usual
workaround: the prompt is repeated in front of each completion (more tokens).

Usage: python flashmask3_e2e.py --out results/ [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CFG = dict(vocab=151936, d=2048, layers=28, heads=16, kv_heads=8, head_dim=128, ffn=6144,
           rope_theta=1e6, eps=1e-6)


# ------------------------------------------------------------------ kernels
def load_kernels():
    """FLASHMASK3_KERNEL_DIR: a local kernel folder holding build/ (e.g. a kernel-builder build
    of this repository); otherwise the published package yhna/flashmask3-kernel."""
    import os
    from kernels import get_kernel, get_local_kernel
    path = os.environ.get("FLASHMASK3_KERNEL_DIR")
    if not path:
        from huggingface_hub import snapshot_download
        path = snapshot_download("yhna/flashmask3-kernel")
    fm3 = get_local_kernel(Path(path))
    meta = sorted(Path(path).glob("build/*/metadata.json"))
    prov = json.loads(meta[0].read_text()).get("provenance") if meta else None
    fa3 = get_kernel("kernels-community/flash-attn3", revision="main")
    return fm3, fa3, prov


# ------------------------------------------------------------------ model
class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        H, Hk, D, d = c["heads"], c["kv_heads"], c["head_dim"], c["d"]
        self.H, self.Hk, self.D = H, Hk, D
        self.q = nn.Linear(d, H * D, bias=False)
        self.k = nn.Linear(d, Hk * D, bias=False)
        self.v = nn.Linear(d, Hk * D, bias=False)
        self.o = nn.Linear(H * D, d, bias=False)
        self.qn = nn.RMSNorm(D, eps=c["eps"])
        self.kn = nn.RMSNorm(D, eps=c["eps"])

    def forward(self, x, cos, sin, attn_fn):
        B, S, _ = x.shape
        q = self.qn(self.q(x).view(B, S, self.H, self.D))
        k = self.kn(self.k(x).view(B, S, self.Hk, self.D))
        v = self.v(x).view(B, S, self.Hk, self.D)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        o = attn_fn(q, k, v)
        return self.o(o.reshape(B, S, self.H * self.D))


def rope(x, cos, sin):  # x [B,S,H,D]; cos/sin [B,S,1,D/2] (fp32)
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1 = nn.RMSNorm(c["d"], eps=c["eps"]); self.n2 = nn.RMSNorm(c["d"], eps=c["eps"])
        self.attn = Attn(c)
        self.gate = nn.Linear(c["d"], c["ffn"], bias=False)
        self.up = nn.Linear(c["d"], c["ffn"], bias=False)
        self.down = nn.Linear(c["ffn"], c["d"], bias=False)

    def forward(self, x, cos, sin, attn_fn):
        x = x + self.attn(self.n1(x), cos, sin, attn_fn)
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c["vocab"], c["d"])
        self.blocks = nn.ModuleList(Block(c) for _ in range(c["layers"]))
        self.norm = nn.RMSNorm(c["d"], eps=c["eps"])
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, c["head_dim"], 2).float() / c["head_dim"]))
        self.register_buffer("inv_freq", inv, persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, pos, labels, attn_fn, ckpt):
        x = self.emb(ids)
        ang = pos.float()[..., None] * self.inv_freq  # [B,S,D/2]
        cos, sin = ang.cos()[:, :, None], ang.sin()[:, :, None]
        for blk in self.blocks:
            if ckpt:
                x = checkpoint(blk, x, cos, sin, attn_fn, use_reentrant=False)
            else:
                x = blk(x, cos, sin, attn_fn)
        h = self.norm(x).view(-1, self.c["d"])
        return chunked_ce(h, self.emb.weight, labels.view(-1))


def _ce_chunk(h, w, y):
    return F.cross_entropy(F.linear(h, w).float(), y, ignore_index=-100, reduction="sum")


def chunked_ce(h, w, y, chunk=4096):
    """Sum of token losses (fp32 logits), 4K tokens at a time so 32K x 152K logits never
    exist at once. Same for every arm."""
    tot = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        tot = tot + checkpoint(_ce_chunk, h[i:i + chunk], w, y[i:i + chunk], use_reentrant=False)
    n = (y != -100).sum().clamp(min=1)
    return tot / n, tot.detach(), n


# ------------------------------------------------------------------ data
def fineweb_docs(n_tokens_needed, seed=0):
    """Token-id lists of FineWeb-Edu documents (Qwen3 tokenizer), shuffled."""
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    docs, total = [], 0
    for ex in ds.shuffle(seed=seed, buffer_size=10000):
        ids = tok(ex["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        docs.append(ids); total += len(ids)
        if total >= n_tokens_needed:
            break
    return docs


def pack_documents(docs, S, n_seqs):
    """Greedy packing; a document that does not fit is split and continues in the next
    sequence as a new document (common practice). Returns list of dict(ids, pos, labels, lens)."""
    out, i, carry = [], 0, None
    for _ in range(n_seqs):
        ids, lens = [], []
        while len(ids) < S:
            d = carry if carry is not None else docs[i % len(docs)]
            if carry is None:
                i += 1
            room = S - len(ids)
            take, carry = (d, None) if len(d) <= room else (d[:room], d[room:])
            ids += take; lens.append(len(take))
        out.append(make_seq(ids, lens, list(range(len(lens)))))
    return out


def make_seq(ids, lens, doc_of_seg, prompt_cols=None):
    """lens: segment lengths. Positions restart per document. Labels = next token inside the
    same segment, -100 at segment ends."""
    pos, labels = [], []
    for L in lens:
        pos += list(range(L))
    o = 0
    for L in lens:
        labels += ids[o + 1:o + L] + [-100]; o += L
    return {"ids": ids, "pos": pos, "labels": labels, "lens": lens}


def doc_meta(seq, device):
    """Mask metadata for a document-packed sequence."""
    lens = torch.tensor(seq["lens"])
    ends = torch.cumsum(lens, 0)
    S = int(ends[-1])
    lts = torch.repeat_interleave(ends, lens).int()  # FlashMask LTS per key column
    cu = torch.cat([torch.zeros(1, dtype=torch.int64), ends]).int()
    return {"S": S, "lts": lts.to(device), "cu": cu.to(device), "max_len": int(lens.max())}


# shared-prompt groups ---------------------------------------------------------------
def make_groups(n_groups, G, rng, vocab):
    """Prompt length ~ U[256, 2048]; completion length ~ lognormal(median 1024), clipped
    to [64, 3072]. Token ids random (values do not affect speed)."""
    groups = []
    for _ in range(n_groups):
        P = rng.randint(256, 2048)
        Ls = [int(min(3072, max(64, rng.lognormvariate(math.log(1024), 0.6)))) for _ in range(G)]
        prompt = [rng.randrange(vocab) for _ in range(P)]
        comps = [[rng.randrange(vocab) for _ in range(L)] for L in Ls]
        groups.append((prompt, comps))
    return groups


def pack_groups_shared(groups, S):
    """Each group laid out once: prompt, c1..cG. Groups packed whole into S-token sequences,
    padding at the end. Loss only on completion tokens. Returns seqs + LTS bounds."""
    seqs = []
    def flush(cur):
        ids, pos, labels, lts = [], [], [], []
        for prompt, comps in cur:
            P = len(prompt)
            g0 = len(ids)
            gend = g0 + P + sum(len(c) for c in comps)
            ids += prompt; pos += list(range(P)); labels += [-100] * P; lts += [gend] * P
            for c in comps:
                s = len(ids); e = s + len(c)
                ids += c; pos += list(range(P, P + len(c)))
                labels += c[1:] + [-100]; lts += [e] * len(c)
        pad = S - len(ids)
        if pad:
            s = len(ids)
            ids += [0] * pad; pos += list(range(pad)); labels += [-100] * pad; lts += [S] * pad
        seqs.append({"ids": ids, "pos": pos, "labels": labels, "lts": lts})
    for b in first_fit_decreasing(groups, lambda g: len(g[0]) + sum(len(c) for c in g[1]), S):
        flush(b)
    return seqs


def pack_groups_repeated(groups, S):
    """Varlen workaround: one document per completion = prompt + completion. Documents
    packed whole into S-token sequences (padding at the end); loss on completion tokens."""
    docs = []
    for prompt, comps in groups:
        P = len(prompt)
        for c in comps:
            docs.append((prompt + c, P))
    seqs = []
    def flush(cur):
        ids, pos, labels, lens = [], [], [], []
        for d, P in cur:
            ids += d; pos += list(range(len(d))); lens.append(len(d))
            labels += [-100] * P + d[P + 1:] + [-100]
        pad = S - len(ids)
        if pad:
            ids += [0] * pad; pos += list(range(pad)); labels += [-100] * pad; lens.append(pad)
        seqs.append({"ids": ids, "pos": pos, "labels": labels, "lens": lens})
    for b in first_fit_decreasing(docs, lambda d: len(d[0]), S):
        flush(b)
    return seqs


def first_fit_decreasing(items, size, S):
    """Bin packing used for both RL layouts, so padding is low and comparable."""
    bins, room = [], []
    for it in sorted(items, key=size, reverse=True):
        n = size(it)
        assert n <= S, n
        for i, r in enumerate(room):
            if n <= r:
                bins[i].append(it); room[i] -= n
                break
        else:
            bins.append([it]); room.append(S - n)
    return bins


# ------------------------------------------------------------------ attention arms
def make_attn(arm, meta, fm3, fa3, flex_compiled, device):
    S = meta["S"]
    if arm == "fm3":
        se = meta["lts"].view(1, 1, S, 1)
        return lambda q, k, v: fm3.flashmask_attention(q, k, v, se, causal=True)
    if arm == "fa3_varlen":
        cu, mx = meta["cu"], meta["max_len"]
        def f(q, k, v):
            o = fa3.flash_attn_varlen_func(q[0], k[0], v[0], cu, cu, mx, mx, causal=True)
            o = o[0] if isinstance(o, tuple) else o
            return o.unsqueeze(0)
        return f
    if arm == "fa3_causal":
        def f(q, k, v):
            o = fa3.flash_attn_func(q, k, v, causal=True)
            return o[0] if isinstance(o, tuple) else o
        return f
    if arm == "flex":
        from torch.nn.attention.flex_attention import create_block_mask
        lts = meta["lts"]
        def mask_mod(b, h, qi, ki):
            return (ki <= qi) & (qi < lts[ki])
        bm = create_block_mask(mask_mod, B=None, H=None, Q_LEN=S, KV_LEN=S, device=device)
        def f(q, k, v):
            o = flex_compiled(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), block_mask=bm, enable_gqa=True)
            return o.transpose(1, 2)
        return f
    raise ValueError(arm)


def to_dev(seq, device):
    t = lambda k: torch.tensor(seq[k], device=device).view(1, -1)  # noqa: E731
    return t("ids"), t("pos"), t("labels")


def meta_for(seq, device):
    if "lts" in seq:  # shared-prompt layout: no cu_seqlens equivalent
        S = len(seq["ids"])
        return {"S": S, "lts": torch.tensor(seq["lts"], dtype=torch.int32, device=device)}
    return doc_meta(seq, device)


# ------------------------------------------------------------------ correctness
def attn_reference(q, k, v, lts):
    S = q.shape[1]; rep = q.shape[2] // k.shape[2]
    qf, kf, vf = q.float().transpose(1, 2), k.float().repeat_interleave(rep, 2).transpose(1, 2), v.float().repeat_interleave(rep, 2).transpose(1, 2)
    s = (qf @ kf.transpose(-1, -2)) * q.shape[-1] ** -0.5
    r = torch.arange(S, device=q.device)
    allow = (r[None, :] <= r[:, None]) & (r[:, None] < lts[None, :].long())
    p = torch.softmax(s.masked_fill(~allow, float("-inf")), -1)
    return (p @ vf).transpose(1, 2)


def attention_check(docs, fm3, fa3, flex_compiled, device):
    """Real document lengths, GQA 16/8, S=4096: each arm vs an fp32 dense reference."""
    torch.manual_seed(0)
    seq = pack_documents(docs, 4096, 1)[0]
    meta = doc_meta(seq, device)
    q = torch.randn(1, 4096, 16, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 4096, 8, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 4096, 8, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(1, 4096, 16, 128, device=device, dtype=torch.bfloat16)
    q32, k32, v32 = (t.detach().float().requires_grad_() for t in (q, k, v))
    ref = attn_reference(q32, k32, v32, meta["lts"]); ref.backward(g.float())
    res = {"n_docs": len(seq["lens"])}
    for arm in ("fm3", "fa3_varlen", "flex"):
        for t in (q, k, v):
            t.grad = None
        o = make_attn(arm, meta, fm3, fa3, flex_compiled, device)(q, k, v)
        o.backward(g)
        res[arm] = {"out_maxabs": (o.float() - ref).abs().max().item()}
        for n, t, r in (("dq", q, q32), ("dk", k, k32), ("dv", v, v32)):
            res[arm][f"{n}_relL2"] = ((t.grad.float() - r.grad).norm() / r.grad.norm()).item()
    return res


# ------------------------------------------------------------------ timing
def run_steps(model, opt, seqs_per_step, arm, kernels_, device, ckpt, n_warm, n_meas):
    fm3, fa3, flex_compiled = kernels_
    ts, losses, it = [], [], iter(seqs_per_step)
    for step in range(n_warm + n_meas):
        batch = next(it)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        tot_loss, tot_n = 0.0, 0
        for seq in batch:
            ids, pos, lab = to_dev(seq, device)
            meta = meta_for(seq, device)
            attn = make_attn(arm, meta, fm3, fa3, flex_compiled, device)
            loss, s, n = model(ids, pos, lab, attn, ckpt)
            (loss / len(batch)).backward()
            tot_loss += s; tot_n += n
        opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        losses.append((tot_loss / tot_n).item())
        if step >= n_warm:
            ts.append(dt)
    return statistics.median(ts), ts, losses


def first_batch_check(model, init_state, batch, arm, kernels_, device, ckpt):
    """Loss and gradient of one micro-batch at the initial weights, no optimizer step."""
    fm3, fa3, flex_compiled = kernels_
    model.load_state_dict(init_state)
    model.zero_grad(set_to_none=True)
    seq = batch[0]
    ids, pos, lab = to_dev(seq, device)
    loss, s, n = model(ids, pos, lab, make_attn(arm, meta_for(seq, device), fm3, fa3, flex_compiled, device), ckpt)
    loss.backward()
    g = torch.cat([model.blocks[0].attn.q.weight.grad.float().flatten(), model.blocks[-1].attn.o.weight.grad.float().flatten()])
    model.zero_grad(set_to_none=True)
    return loss.item(), g


def attn_microbench(meta, arm, kernels_, device, H=16, Hk=8, D=128):
    """One attention layer fwd+bwd on the same mask, for the kernel-level share."""
    fm3, fa3, flex_compiled = kernels_
    S = meta["S"]
    q = torch.randn(1, S, H, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, S, Hk, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, S, Hk, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    fn = make_attn(arm, meta, fm3, fa3, flex_compiled, device)
    g = torch.randn(1, S, H, D, device=device, dtype=torch.bfloat16)
    def it():
        fn(q, k, v).backward(g)
    for _ in range(5):
        it()
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); it(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workloads", default="docs,grpo")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    n_warm, n_meas = (1, 2) if args.quick else (2, 5)
    TOK_PER_STEP = 65536

    from torch.nn.attention.flex_attention import flex_attention
    fm3, fa3, prov = load_kernels()
    flex_compiled = torch.compile(flex_attention, dynamic=False)
    kernels_ = (fm3, fa3, flex_compiled)
    env = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda}
    import kernels as _k
    env["kernels"] = _k.__version__
    env["flashmask3_build_provenance"] = prov
    print(env, flush=True)
    R = {"env": env, "model": dict(CFG, note="Qwen3-1.7B shape, random init, bf16 weights, fused AdamW"),
         "tokens_per_step": TOK_PER_STEP, "warmup_steps": n_warm, "measured_steps": n_meas}

    t0 = time.time()
    docs = fineweb_docs((n_warm + n_meas + 1) * TOK_PER_STEP * 2 + 200_000)
    lens = sorted(len(d) for d in docs)
    R["doc_lengths"] = {"n": len(lens), "mean": sum(lens) / len(lens), "median": lens[len(lens) // 2],
                        "p90": lens[int(0.9 * len(lens))], "max": lens[-1], "source": "HuggingFaceFW/fineweb-edu sample-10BT, Qwen3 tokenizer"}
    print("docs", R["doc_lengths"], f"{time.time() - t0:.0f}s", flush=True)

    R["attention_check"] = attention_check(docs, fm3, fa3, flex_compiled, device)
    print("attention_check", R["attention_check"], flush=True)

    torch.manual_seed(0)
    model = Model(CFG).to(device, torch.bfloat16)
    init_state = {k: v.clone() for k, v in model.state_dict().items()}
    R["params_B"] = sum(p.numel() for p in model.parameters()) / 1e9

    def fresh():
        model.load_state_dict(init_state)
        return torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)

    if "docs" in args.workloads:
        R["docs"] = []
        for S, ckpt in ((8192, False), (32768, True)):
            n_mb = TOK_PER_STEP // S
            seqs = pack_documents(docs, S, n_mb * (n_warm + n_meas))
            steps = [seqs[i * n_mb:(i + 1) * n_mb] for i in range(n_warm + n_meas)]
            docs_per_seq = [len(s["lens"]) for s in seqs]
            row = {"S": S, "micro_batches_per_step": n_mb, "activation_checkpointing": ckpt,
                   "docs_per_seq_mean": sum(docs_per_seq) / len(docs_per_seq)}
            meta0 = doc_meta(seqs[0], device)
            ref_g, ref_loss = None, None
            for arm in ("fa3_varlen", "fm3", "flex", "fa3_causal"):
                l0, g = first_batch_check(model, init_state, steps[0], arm, kernels_, device, ckpt)
                if arm == "fa3_varlen":
                    ref_g, ref_loss = g, l0
                    # run-to-run noise floor: the same arm again (FA3's backward uses atomics)
                    l1, g1 = first_batch_check(model, init_state, steps[0], arm, kernels_, device, ckpt)
                    row["noise_floor_fa3_varlen_rerun"] = {"loss_absdiff": abs(l1 - l0),
                                                           "grad_relL2": ((g1 - g).norm() / g.norm()).item()}
                opt = fresh(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                try:
                    med, ts, losses = run_steps(model, opt, steps, arm, kernels_, device, ckpt, n_warm, n_meas)
                    row[arm] = {"step_s": med, "tok_per_s": TOK_PER_STEP / med, "step_times": ts, "losses": losses,
                                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                                "first_mb_loss": l0, "first_mb_loss_absdiff_vs_fa3_varlen": abs(l0 - ref_loss),
                                "first_mb_grad_relL2_vs_fa3_varlen": ((g - ref_g).norm() / ref_g.norm()).item(),
                                "attn_layer_fwd_bwd_ms": attn_microbench(meta0, arm, kernels_, device)}
                except torch.OutOfMemoryError:
                    row[arm] = {"oom": True}
                del opt
                print("docs", S, arm, {k: v for k, v in row[arm].items() if k not in ("step_times",)}, flush=True)
            R["docs"].append(row)
            (out / "flashmask3_e2e.json").write_text(json.dumps(R, indent=2))

    if "grpo" in args.workloads:
        S, G = 32768, 8
        rng = random.Random(0)
        groups = make_groups(48 if not args.quick else 16, G, rng, CFG["vocab"])
        shared = pack_groups_shared(groups, S)
        rep = pack_groups_repeated(groups, S)
        comp_tokens = sum(sum(len(c) for c in cs) for _, cs in groups)
        row = {"S": S, "G": G, "groups": len(groups), "completion_tokens": comp_tokens,
               "seqs_shared": len(shared), "seqs_repeated_prompt": len(rep),
               "tokens_shared": len(shared) * S, "tokens_repeated_prompt": len(rep) * S,
               "real_tokens_shared": sum(len(p) + sum(len(c) for c in cs) for p, cs in groups),
               "real_tokens_repeated_prompt": sum(len(cs) * len(p) + sum(len(c) for c in cs) for p, cs in groups),
               "activation_checkpointing": True}
        print("grpo layout", row, flush=True)
        # One pass over all groups = one optimizer step (all micro-batches accumulated).
        # Time it twice after a warm-up pass; report the median of the measured passes.
        arms = {"fm3": shared, "flex": shared, "fa3_varlen": rep}
        for arm, seqs in arms.items():
            opt = fresh(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            med, ts, losses = run_steps(model, opt, [seqs] * (1 + 2), arm, kernels_, device, True, 1, 2)
            # completion-token loss sum at the initial weights (first pass) is the
            # equivalence check between the shared layout and the repeated-prompt layout
            row[arm] = {"pass_s": med, "pass_times": ts, "groups_per_s": len(groups) / med,
                        "completion_tok_per_s": comp_tokens / med, "first_pass_mean_loss": losses[0],
                        "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
            del opt
            print("grpo", arm, row[arm], flush=True)
        R["grpo"] = row
    (out / "flashmask3_e2e.json").write_text(json.dumps(R, indent=2))
    print("wrote", out / "flashmask3_e2e.json", flush=True)


if __name__ == "__main__":
    main()
