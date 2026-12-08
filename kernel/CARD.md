---
license: apache-2.0
tags:
- kernel
- attention
- flashmask
---

# FlashMask-3 (Hopper, head dim 128, bf16)

The FlashMask-3 attention kernel from PaddlePaddle/flash-attention commit `1f3e4bb`
(`csrc/flashmask_v2`, the kernel PaddlePaddle 3.4.0 ships as `libflashmaskv2.so`), packaged
for the Hugging Face [`kernels`](https://github.com/huggingface/kernels) library with its
upstream PyTorch host code. Paper: [FlashMask-3](https://arxiv.org/abs/2610.17901),
NeurIPS 2026. Reproduction: https://github.com/yhna940/neurips26-flashmask3-2610.17901.

Built for one configuration, the one the reproduction measured: SM90 (H100/H800),
head dimension 128, bfloat16, forward and backward. Split-KV, paged KV, softcap, PackGQA,
FP16, and FP8 paths are compiled out with the kernel's own switches, as PaddlePaddle's
build does by default.

## Use

```python
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from kernels import get_local_kernel

fm3 = get_local_kernel(Path(snapshot_download("yhna/flashmask3-kernel")))

B, S, H, D = 1, 8192, 32, 128
q, k, v = (torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
# Causal documents of 3000, 3000, 2192 tokens: key j is hidden from rows >= end of its document.
ends = torch.repeat_interleave(torch.tensor([3000, 6000, 8192]), torch.tensor([3000, 3000, 2192]))
startend_row_indices = ends.int().view(1, 1, S, 1).cuda()
out = fm3.flashmask_attention(q, k, v, startend_row_indices, causal=True)
out.sum().backward()
```

`startend_row_indices` is FlashMask's column-wise mask: int32 `[batch, 1 or heads, seq_k, n]`
with n = 1 (LTS, causal), 2 (LTS, LTE when causal; LTS, UTE otherwise), or 4 (LTS, LTE,
UTS, UTE). Rows in [LTS, LTE) and [UTS, UTE) of key column j are masked.

## Tests

`tests/test_flashmask3.py` compares forward output and q/k/v gradients with an fp32 PyTorch
reference on six masks at 1K and 4K tokens; `benchmarks/benchmark.py` times three masks at
8K and 32K. On an H100 both pass (`logs/h100/kernel_test.log` in the repository).

## Build

`kernel/sync_from_vendor.py` regenerates `flashmask3_cuda/` and the Torch binding from the
vendored upstream files (`--check` verifies them); see the repository README for the
`kernel-builder` command.

Provenance: the `torch214-cu130-x86_64-linux` build records repository commit `42e8a71`
with `dirty: true`. Files outside `kernel/` (README, report scripts) were edited while it
built. Before release the repository history was rewritten to stop redistributing the
authors' benchmark harness (it has no license), and `42e8a71` became `8aa49f0`; the trees
are otherwise identical. `kernel/` and `third_party/flash-attention/` are the same at
`8aa49f0` and later commits.

## License

Apache-2.0, as upstream (copyright the FlashAttention and PaddlePaddle authors).
