"""Correctness of the packaged FlashMask-3 kernel against an fp32 PyTorch reference.

The kernel is loaded the way users load it: from FLASHMASK3_KERNEL_DIR (a local build or
a downloaded snapshot of the Hub repo) with `kernels.get_local_kernel`, otherwise from the
Hub repo yhna/flashmask3-kernel. Needs an SM90 GPU.

    FLASHMASK3_KERNEL_DIR=kernel pytest kernel/tests -q
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="FlashMask-3 needs an SM90 (Hopper) GPU")


@pytest.fixture(scope="module")
def fm3():
    from kernels import get_local_kernel
    path = os.environ.get("FLASHMASK3_KERNEL_DIR")
    if not path:
        from huggingface_hub import snapshot_download
        path = snapshot_download("yhna/flashmask3-kernel")
    return get_local_kernel(Path(path))


def dense_mask(se: torch.Tensor | None, S: int, causal: bool) -> torch.Tensor:
    """FlashMask column-wise bounds -> [B, Hm, S, S] bool (True = attend)."""
    rows = torch.arange(S, device="cuda").view(1, 1, S, 1)
    cols = torch.arange(S, device="cuda").view(1, 1, 1, S)
    if se is None:
        m = torch.ones(1, 1, S, S, dtype=torch.bool, device="cuda")
        return m & (cols <= rows) if causal else m
    nb = se.shape[-1]
    lts = se[..., 0].unsqueeze(2)
    has_end = (causal and nb == 2) or (not causal and nb == 4)
    lte = se[..., 1].unsqueeze(2) if has_end else torch.full_like(lts, S)
    masked = (rows >= lts) & (rows < lte)
    if causal:
        masked |= cols > rows
    elif has_end:
        masked |= (rows >= se[..., 2].unsqueeze(2)) & (rows < se[..., 3].unsqueeze(2))
    else:
        masked |= rows < se[..., 1].unsqueeze(2)
    return ~masked


def reference(q, k, v, allow):
    qf, kf, vf = (x.float().transpose(1, 2) for x in (q, k, v))
    s = (qf @ kf.transpose(-1, -2)) * q.shape[-1] ** -0.5
    s = s.masked_fill(~allow, float("-inf"))
    p = torch.softmax(s, dim=-1).nan_to_num(0.0)
    return (p @ vf).transpose(1, 2)


def masks(S: int):
    """A few of the paper's masks, built like the authors' harness builds them."""
    docs = torch.tensor([S // 4, S // 2, S - S // 4 - S // 2], device="cuda")
    ends = torch.repeat_interleave(torch.cumsum(docs, 0), docs).int()
    starts = torch.repeat_interleave(torch.cumsum(docs, 0) - docs, docs).int()
    w = S // 16
    sw = torch.clamp(torch.arange(w, S + w, device="cuda"), max=S).int()
    return {
        "causal": (None, True),
        "full": (None, False),
        "sliding_window": (sw.view(1, 1, S, 1), True),
        "causal_document": (ends.view(1, 1, S, 1), True),
        "document": (torch.stack([ends, starts], -1).view(1, 1, S, 2), False),
        "prefix_lm_causal": (torch.cat([torch.full((S // 2,), S, device="cuda"),
                                        torch.arange(S // 2, S, device="cuda")]).int().view(1, 1, S, 1), True),
    }


@pytest.mark.parametrize("S", [1024, 4096])
@pytest.mark.parametrize("name", ["causal", "full", "sliding_window", "causal_document", "document", "prefix_lm_causal"])
def test_forward_backward(fm3, S, name):
    torch.manual_seed(0)
    B, H, D = 2, 4, 128
    se, causal = masks(S)[name]
    if se is not None:
        se = se.expand(B, -1, -1, -1).contiguous()
    q, k, v = (torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    out = fm3.flashmask_attention(q, k, v, se, causal=causal)
    g = torch.randn_like(out)
    out.backward(g)
    grads = [x.grad.clone() for x in (q, k, v)]

    q32, k32, v32 = (x.detach().float().requires_grad_() for x in (q, k, v))
    ref = reference(q32, k32, v32, dense_mask(se, S, causal))
    ref.backward(g.float())
    assert (out.float() - ref).abs().max().item() < 2e-2
    for got, want in zip(grads, (q32.grad, k32.grad, v32.grad)):
        assert (got.float() - want).abs().max().item() < 5e-2 * max(1.0, want.abs().max().item())
