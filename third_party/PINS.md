# Pinned upstream code

Each folder is an exact copy (`git archive`) of the upstream repository at the commit below.
Nothing in here is edited; adaptations live in `scripts/`. The authors' harness is pinned
here too but not redistributed, because its repository has no license file.

| Folder | Upstream | Commit | Why this commit |
|---|---|---|---|
| `flash-attention/` (only `csrc/flashmask_v2`, `LICENSE`, `AUTHORS`) | https://github.com/PaddlePaddle/flash-attention | `1f3e4bb9aaa0dbefa96181bf6026e810f3ebecc1` (2026-05-26) | The `third_party/flashattn` submodule of PaddlePaddle v3.4.0 (released 2026-09-11), the release whose `libflashmaskv2.so` we run. `csrc/flashmask_v2` is the FlashMask-3 Hopper kernel (FlashMask's README: "C++/CUDA FlashMask-3 ... called through the `_C_ops.flashmask_attention_v2` APIs"). Its CUTLASS submodule is `afa1772203677c5118fcd82537a9c8fefbcc7008`, the "CUTLASS afa177" the paper lists. The `cutlass/` gitlink is empty here. |
| `test_flashmask/` (not committed: fetched by `scripts/fetch_harness.sh` and by the Modal images) | https://github.com/umiswing/test_flashmask | `5003ea867f74f066735f658120227bf9e08fbb1a` (2026-09-17) | The authors' benchmark harness (FlashMask, FlexAttention, MagiAttention scripts and the document-length samples). Last commit before the paper (2026-10-13); the first one with all 12 masks enabled. The upstream repository has no LICENSE file, so it is fetched by commit id (git verifies the content) rather than copied here. |

Not vendored, pinned by version inside the Modal images (`scripts/images.py`):

- PaddlePaddle `paddlepaddle-gpu==3.4.0` (cu129 wheel, SHA-256 `2b950cffd8cb88b384867b7acd07ea15e08f3dfb4612d8ed92232cc430f8d343` for cp312), which ships `libflashmaskv2.so` (FlashMask-3), `libflashattnv3.so` (FA3), and `libflashattn.so` (FlashMask on the FA2 code path).
- MagiAttention `d97b726bd74c6a2e258fe8608a652e6eb355fa2f` (the paper's "d97b72").
- PyTorch 2.8.0 for FlexAttention, as in the paper.
- FlashAttention-3 for Table 6 from the Hugging Face `kernels-community/flash-attn3` build at revision `e29f138fc363b396e5d2706c8a5f6fa7d36f41e0`.
