"""A vectorized copy of the harness's `flashmask_block_sparsity` (benchmark_flashmask.py).

The harness walks every (batch, head, q-block, k-block) in Python. At S = 128K that is
33.5 million iterations per mask, about a minute of an idle H100 per measurement. This
function applies the same classification with NumPy broadcasting and returns the same
number; `scripts/test_fast_sparsity.py` checks equality against the original on every
mask of the 4K samples.

The classification (from the original, unchanged): a 128 x 128 tile (q-block i,
k-block j) is skipped when causal and j > i, or when the whole q-block lies inside the
masked interval [LTS, LTE) of every key in the k-block, or inside [UTS, UTE). Every other
tile counts as dense. Sparsity = skipped tiles * 128 * 128 / (B * H * S * SKV).
"""

from __future__ import annotations

import numpy as np


def _np(x):
    return x.cpu().detach().numpy() if hasattr(x, "cpu") else np.asarray(x)


def flashmask_block_sparsity(causal, flashmask, B=None, H=None, HKV=None, S=None, SKV=None,
                             KV_BLOCK_SIZE=128, Q_BLOCK_SIZE=128):
    if flashmask is None and not causal:
        return 0.0
    if flashmask is None and causal:
        assert S == SKV
        Br, Bc = Q_BLOCK_SIZE, KV_BLOCK_SIZE
        Tr, Tc = S // Br, SKV // Bc
        num_sparse_blocks = Tr * (Tc - 1) // 2 * B * H
        return (num_sparse_blocks * Bc * Br) / (B * H * S * SKV)

    fm = _np(flashmask)
    LTS = LTE = UTS = UTE = None
    if fm.shape[-1] == 4:
        LTS, LTE, UTS, UTE = (fm[..., k] for k in range(4))
    elif fm.shape[-1] == 2 and causal:
        LTS, LTE = fm[..., 0], fm[..., 1]
    elif fm.shape[-1] == 2 and not causal:
        LTS, UTE = fm[..., 0], fm[..., 1]
    else:
        LTS = fm[..., 0]

    Br, Bc = min(Q_BLOCK_SIZE, S), min(KV_BLOCK_SIZE, SKV)
    shape = next(x.shape for x in (UTE, UTS, LTE, LTS) if x is not None)
    Bm, H_mask, S_mask = shape
    Tr, Tc = S_mask // Br, SKV // Bc

    def blocks(x, fill):
        x = np.full((Bm, H_mask, SKV), fill, dtype=np.int64) if x is None else x.astype(np.int64)
        x = x.reshape(Bm, H_mask, -1, Bc)
        return x.max(-1), x.min(-1)

    lts_max, lts_min = blocks(LTS, S_mask)
    lte_max, lte_min = blocks(LTE, S_mask)
    uts_max, uts_min = blocks(UTS, 0)
    if UTE is None:
        assert S_mask == SKV
        UTE = np.tile(np.arange(S_mask, dtype=np.int64).reshape(1, 1, S_mask), (Bm, H_mask, 1))
    ute_max, ute_min = blocks(UTE, 0)

    i = np.arange(Tr).reshape(Tr, 1)
    j = np.arange(Tc).reshape(1, Tc)
    lo, hi = i * Br, (i + 1) * Br
    dense = 0
    for b in range(Bm):
        for h in range(H_mask):
            skip = (lo >= lts_max[b, h][None, :]) & (hi <= lte_min[b, h][None, :])
            skip |= (lo >= uts_max[b, h][None, :]) & (hi <= ute_min[b, h][None, :])
            if causal:
                skip |= j > i
            dense += int((~skip).sum())
    # The original visits every query head and maps it to mask head q_head // (H // H_mask),
    # so each mask head is counted H // H_mask times.
    dense *= H // H_mask
    num_sparse_blocks = Bm * H * Tc * Tr - dense
    return (num_sparse_blocks * Bc * Br) / (Bm * H * S_mask * SKV)
