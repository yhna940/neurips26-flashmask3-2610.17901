"""FlashMask-3 attention (Hopper, head dim 128, bf16) for PyTorch.

The CUDA kernel is FlashMask-3 from PaddlePaddle/flash-attention 1f3e4bb
(csrc/flashmask_v2, the kernel PaddlePaddle 3.4.0 ships), built with its upstream PyTorch
host code. The autograd wrapper follows `FlashMaskFunc` in
flashmask/flash_mask/flashmask_attention_v3/interface_torch.py of the same commit
(Apache-2.0).

    import torch
    from kernels import get_local_kernel
    fm3 = get_local_kernel(path)
    out = fm3.flashmask_attention(q, k, v, startend_row_indices, causal=True)

Shapes: q, k, v are [batch, seq, heads, 128] bf16 on an SM90 GPU; startend_row_indices is
int32 [batch, 1 or heads, seq_k, 1 | 2 | 4] (FlashMask's column-wise bounds: LTS, LTE,
UTS, UTE), or None for plain (causal) attention, which passes bounds that mask nothing.
"""

from __future__ import annotations

import torch

from ._ops import ops

__all__ = ["flashmask_attention", "fwd", "bwd"]


def _bounds(q, k, startend_row_indices, causal):
    """The FlashMask-3 kernel always reads bounds (PaddlePaddle sends unmasked calls to FA3
    instead), so plain causal or full attention gets bounds that mask nothing:
    LTS = seq_k for causal, and (LTS, UTE) = (seq_k, 0) for full attention."""
    if startend_row_indices is not None:
        return startend_row_indices
    B, Sk = k.shape[0], k.shape[1]
    lts = torch.full((B, 1, Sk, 1), Sk, dtype=torch.int32, device=k.device)
    return lts if causal else torch.cat([lts, torch.zeros_like(lts)], dim=-1)


def fwd(q, k, v, startend_row_indices=None, *, causal=False, softmax_scale=None):
    """Forward kernel call; returns (out, softmax_lse)."""
    startend_row_indices = _bounds(q, k, startend_row_indices, causal)
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    return ops.fwd(q, k, v, softmax_scale=scale, is_causal=causal,
                   startend_row_indices=startend_row_indices)


def bwd(dout, q, k, v, out, lse, startend_row_indices=None, *, causal=False, softmax_scale=None,
        deterministic=False):
    """Backward kernel call; returns (dq, dk, dv)."""
    startend_row_indices = _bounds(q, k, startend_row_indices, causal)
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    return ops.bwd(dout, q, k, v, out, lse, startend_row_indices=startend_row_indices,
                   softmax_scale=scale, is_causal=causal, deterministic=deterministic)


class _FlashMaskFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, startend_row_indices, causal, softmax_scale, deterministic):
        out, lse = fwd(q, k, v, startend_row_indices, causal=causal, softmax_scale=softmax_scale)
        ctx.save_for_backward(q, k, v, out, lse, startend_row_indices)
        ctx.causal, ctx.softmax_scale, ctx.deterministic = causal, softmax_scale, deterministic
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, startend_row_indices = ctx.saved_tensors
        dq, dk, dv = bwd(dout.contiguous(), q, k, v, out, lse, startend_row_indices,
                         causal=ctx.causal, softmax_scale=ctx.softmax_scale,
                         deterministic=ctx.deterministic)
        return dq, dk, dv, None, None, None, None


def flashmask_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        startend_row_indices: torch.Tensor | None = None, *, causal: bool = False,
                        softmax_scale: float | None = None, deterministic: bool = False) -> torch.Tensor:
    """softmax(Q K^T * scale + M) V with M given by FlashMask column-wise bounds."""
    return _FlashMaskFunc.apply(q, k, v, startend_row_indices, causal, softmax_scale, deterministic)
