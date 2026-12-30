---
title: FlashMask-3, reproduced
emoji: 🎭
colorFrom: gray
colorTo: blue
sdk: static
app_file: explainer/index.html
pinned: false
license: mit
short_description: FlashMask-3 tile skipping on Hopper, re-measured on H100
tags:
  - neurips-2026
  - reproducibility
  - modal
---

# Reproducing FlashMask-3 on one H100 (arXiv 2610.17901)

Reproduction of the single-GPU kernel claims of **FlashMask-3: Efficient and Expressive
Mask-Aware Distributed Attention** (Wang et al., NeurIPS 2026) for the NeurIPS 2026 x ML
Intern Repro Hackathon.

- Space (explainer page + this reproduction): [yhna/flashmask3-repro-neurips26](https://huggingface.co/spaces/yhna/flashmask3-repro-neurips26)
- Kernel package: [yhna/flashmask3-kernel](https://huggingface.co/yhna/flashmask3-kernel)
- Agent trace: [yhna/agent-trace-flashmask3-repro-neurips26](https://huggingface.co/datasets/yhna/agent-trace-flashmask3-repro-neurips26)
- Entry point: `reproduce.sh`; summary numbers: [`results.json`](results.json)

## Verdict

<!-- VERDICT:START -->
**On the hackathon form: verified**, judged on the claim list's claim for this paper (Table 6: FlashMask-3 ahead of FlexAttention and MagiAttention by more than the summed std in all 9 Sliding Window / Causal Document / Document settings): 9/9 cells. That check was added on 2026-12-12, after the measurements, from numbers already measured; see "Decisions made after the first measurement" in REPORT.md.

**Pre-registered overall: consistent** (the weakest of the claims below, by the rules committed before the first measurement; unchanged).

| Claim | Paper | Ours | Verdict |
|---|---|---|---|
| Claim list (added after measurement): FlashMask-3 > FlexAttention and MagiAttention by more than the summed std, 9 settings | 9/9 | 9/9 | verified |
| Fig. 5: FlashMask-3 vs FlashMask, geomean fwd+bwd TFLOPs/s gain | +82.6% (range +44.9% to +140.5%) | +83.5% (range +48.7% to +142.5%, 36/36 cells) | verified |
| Fig. 5: FlashMask-3 vs FlexAttention, geomean fwd+bwd TFLOPs/s gain | +55.3% (range +33.6% to +70.5%) | +50.3% (range +23.7% to +68.0%, 36/36 cells) | verified |
| Fig. 5: FlashMask-3 vs MagiAttention, geomean fwd+bwd TFLOPs/s gain | +15.0% (range +2.0% to +44.1%) | +27.5% (range -2.0% to +92.8%, 33/33 cells) | verified |
| Table 6: FlashMask-3 / FA3 within 0.07 of the paper, 128K ratio >= 0.85 | 15/15 | 8/15 matched, 128K min 0.96 | consistent |
| Table 7: FlashMask / FlashMask-3 forward within 0.10, FlashMask-3 faster | 15/15 | 15/15 matched, 15 wins | verified |
| Table 7: FA3-style Hopper port column | published | no released code | not testable |
| Supplementary: Tables 6 / 7 with Full and Causal sent to FA3 (no bounds) | - | 7/15 and 14/15 matched | consistent / verified |
<!-- VERDICT:END -->

The verdict words and rules are defined in `scripts/make_report.py`, committed in
`dd96763` before the first H100 measurement, and self-tested on the paper's own numbers
(`python scripts/make_report.py --self-test`). Full per-cell tables: [REPORT.md](REPORT.md).

In short: FlashMask-3's own throughput matches the paper's Figure 9 within 1% on 28 of the
36 (mask, length) cells and within 6.4% on all of them; FlashMask is within 6.2% everywhere
and FlexAttention within 10% on 34 cells.
The gains over FlashMask (+83.5% vs +82.6%) and FlexAttention (+50.3% vs +55.3%)
reproduce. The gain over MagiAttention is larger than published (+27.5% vs +15.0%; +19.5%
by time): our MagiAttention is slower than the paper's on causal blockwise, prefix-LM
document, and QK-sparse masks. Table 7 (forward, FlashMask-3 vs FlashMask) reproduces
cell by cell. Table 6 (FlashMask-3 vs FA3) holds in direction but our FlashMask-3 is
closer to FA3 than published at 8K and 32K, so only 8 of 15 cells are within 0.07.

## Takeaway

On one H100, the headline gains reproduce: about +83% over FlashMask and +50% over FlexAttention, close to the paper. The FA3 comparison holds in direction, but our FlashMask-3 lands closer to FA3 than the paper reports.

## Why this concept

Masked attention is used in so many places that a faster, more flexible mask kernel seemed especially meaningful to explain. What confused me was how one compact format could describe so many different masks and still tell the kernel which tiles it can skip. The page first shows how a mask is written as four numbers per key, then follows the kernel as it decides, tile by tile, whether to skip it, apply the mask, or compute it in full.

## Claims tested

| Claim | Where | Bar for `verified` |
|---|---|---|
| FlashMask-3 improves fwd+bwd TFLOPs/s over FlashMask, FlexAttention, MagiAttention by 45-141%, 34-71%, 2-44% (geomean +82.6%, +55.3%, +15.0%) | Abstract, Fig. 5 / 9, Table 4 | geomean gain >= 75% of the paper's and FlashMask-3 ahead in >= 90% of cells |
| FlashMask-3 / FA3 on the five FA3 masks | Table 6 | >= 12 of 15 cells within 0.07 of the paper and every 128K ratio >= 0.85 |
| FlashMask forward / FlashMask-3 forward | Table 7 | >= 12 of 15 cells within 0.10 and FlashMask-3 faster in all 15 |

Out of scope, by decision: context-parallel runs (CP 4-32, Fig. 6, Table 5) and the 128-GPU
118B MoE end-to-end result (Table 1); both need multi-node H100 clusters.

## Setup

| | Paper | This reproduction |
|---|---|---|
| GPU | H100 80GB SXM5 | H100 80GB HBM3 on Modal, one instance per method |
| FlashMask-3, FlashMask, FA3 dispatch | PaddlePaddle, CUDA 12.4, CUTLASS afa177 | PaddlePaddle 3.4.0 (cu129 wheel), whose `libflashmaskv2.so` is built from flash-attention `1f3e4bb` with CUTLASS `afa1772` |
| FlexAttention | PyTorch 2.8.0 | PyTorch 2.8.0 (cu128), attention-gym `d955666` |
| MagiAttention | commit d97b72 | `d97b726` built in NGC PyTorch 25.10 (CUDA 13.0) as its README requires |
| FA3 (Table 6) | not stated | `kernels-community/flash-attn3` revision `e29f138`, torch 2.8 build |
| Shapes | D=128, H=32, B=max(128K/S, 1), bf16 | same |
| Masks and samples | 12 masks, document samples from the harness | the authors' harness `umiswing/test_flashmask` at `5003ea8`, 5 samples per length |
| Timing | 10 warm-up, mean of 50, CUDA events | same, for every method |

Pinned sources are listed in `third_party/PINS.md`. The flash-attention kernel source is
vendored there as an exact copy; the authors' harness has no license file, so it is not
redistributed: the Modal images fetch it by commit id, and `scripts/fetch_harness.sh` does
the same locally.

## What we changed, and why

All in `scripts/`, never in the pinned upstream code:

- `fm_bench.py` calls the harness's own `test_mask` and mask generators; it swaps in a
  vectorized copy of the harness's block-sparsity function (identical output on 74/74
  test cases, `scripts/test_fast_sparsity.py`), because the original Python loop idles
  the GPU for about a minute per cell at 128K.
- The FlexAttention and MagiAttention harnesses time with `triton.testing.do_bench`; we
  use the paper's protocol (10 + 50 CUDA events) for every method.
- The MagiAttention single-GPU script cannot run as released (its `main()` sets up a
  distributed group and reads a missing file). `magi_bench.py` keeps its mask generators,
  density, and call, packs a batch of B sequences as B offset copies of the ranges, and
  clips range ends at S (the Random Eviction generator writes S + 1).
- Without a mask, Paddle sends Full and Causal to FA3. Figure 5 does the same (paper,
  Appendix D.4), but Tables 6 and 7 compare the FlashMask-3 kernel, so those tables use
  `flashmask3_explicit`, the FM3 kernel with bounds that mask nothing. This was decided
  after the first run; the verdict with FA3 dispatch is reported as a supplementary row.

## Findings beyond the verdict

- Correctness at 4K (`logs/h100/check_*.log`): all five kernels match an fp32 reference on
  their own masks (max error 0.017 or less), with two exceptions in MagiAttention run as the
  harness runs it, with `disable_fwd_atomic_reduction=True`: Global Sliding Window (error
  0.12) and Random Eviction (4.29). With the atomic reduction on, those drop to 0.033 and
  0.007, while Share Question, correct with the harness setting (0.009), becomes wrong
  (0.13). The judged numbers keep the harness setting; REPORT lists the other setting too,
  and FlashMask-3 leads in all nine of those cells.
- The harnesses do not build identical masks: FlexAttention and MagiAttention's sliding
  windows differ from FlashMask's by one token at the window edge, and MagiAttention's
  Share Question (94% of elements agree) and Global Sliding Window (99.3%) differ more.
- Each harness counts FLOPs with its own block density, so TFLOPs ratios and time ratios
  differ: over MagiAttention, +27.5% by TFLOPs and +19.5% by time.
- The paper is internally inconsistent in one place: MagiAttention Sliding Window at 8K is
  208 TFLOPs/s in Figure 9 and 166.22 in Table 6.

Hypotheses for the misses, not tested: our MagiAttention build differs from the paper's
(CUDA 13 instead of the paper's 12.4 toolchain for the other methods; build flags unknown),
which could explain its lower causal-blockwise, prefix-LM-document, and QK-sparse numbers;
and the FA3 build or the Paddle FA3 path in the paper may differ from the Hub FA3 we used
for Table 6.

## Reproduce

```bash
uv sync                                   # local tools: modal, numpy
./reproduce.sh --check                    # no GPU: rules self-test, paper numbers, redaction, generated files
modal run scripts/run_on_modal.py --stage check       # correctness and mask cross-check (~$0.5)
modal run --detach scripts/run_on_modal.py --stage bench \
    --methods flashmask3,flashmask,fa3,flashmask3_explicit   # ~$9
modal run --detach scripts/run_on_modal.py --stage bench --methods flex,magi,magi_atomic  # ~$11
python scripts/make_report.py && python explainer/build_data.py
```

Each run streams to a Modal volume; `--stage fetch --tags <tag>` collects a detached run.
The whole reproduction used about 4 H100-hours (~$17 of Modal credit), including the
correctness checks and one run interrupted by a lost local network connection (its
complete cells were recovered with `scripts/salvage_log.py`; see REPORT "Runs").

## Kernel package

`kernel/` packages the measured FlashMask-3 kernel (`csrc/flashmask_v2` at `1f3e4bb`) for
the Hugging Face `kernels` library, with the upstream PyTorch host code from the same
commit: head dim 128, bf16, SM90, forward and backward. `kernel/sync_from_vendor.py`
generates the sources from `third_party/` (`--check` verifies them). Build one variant in
the official builder image:

```bash
docker run --rm --memory 16g --memory-swap 16g -v "$PWD:/work" -w /work/kernel \
  ghcr.io/huggingface/kernel-builder-job:latest bash -c '
  nix profile add github:huggingface/kernels/v0.19.1#packages.x86_64-linux.kernel-builder
  cachix use huggingface
  git config --global --add safe.directory "*"
  V=torch214-cu130-x86_64-linux
  nix build --accept-flake-config -L --max-jobs 1 --cores 1 .#redistributable.$V -o result
  mkdir -p build && cp -rL result/$V build/'
modal run kernel/test_on_modal.py          # tests against an fp32 reference + benchmark on an H100
# the Hub package as users get it: download a snapshot, then
FLASHMASK3_SNAPSHOT=DIR modal run kernel/test_on_modal.py --snapshot DIR
```

Both the local build and the uploaded package pass the 12 tests (forward and backward
against an fp32 reference on six masks; `logs/h100/kernel_test.log`, `kernel_test_hub.log`)
and run at the measured speed. Kernel Hub publishing needs access we do not have, so the
build is a plain model repo:

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from kernels import get_local_kernel
fm3 = get_local_kernel(Path(snapshot_download("yhna/flashmask3-kernel")))
```

End-to-end numbers for this build in a packed training step (document masks and a shared-prompt
RL batch, against FA3 varlen and FlexAttention) are in [`e2e/`](e2e/README.md).

## Limitations

- Context-parallel experiments and the end-to-end MoE run were not attempted.
- Table 7's FA3-style Hopper port column has no released code.
- Each method ran on its own H100 instance; bf16 matmul calibrations of the instances
  (in each result's `meta`) span 700 to 770 TFLOPs/s.
- CUDA 12.9 (Paddle wheel) instead of the paper's 12.4; the paper's exact Paddle build is
  unknown, but the bundled flash-attention commit and CUTLASS match.
- FlexAttention at 8K and 32K comes from the interrupted run, 128K from a rerun on another
  instance.
- `umiswing/test_flashmask` has no license file, so it is fetched from GitHub at `5003ea8`
  rather than included; the reproduction depends on that repository staying available.

## History

Before release, the history was rewritten once to remove the authors' benchmark harness,
which has no license, from every commit; nothing else changed. Commit ids quoted in the
agent trace and in the kernel build metadata are the old ones; the dataset's
`runs/commit-map.txt` maps them to the ids here.

## License

MIT for this repository's code. Vendored code keeps its license (flash-attention:
BSD-3-Clause / Apache-2.0 as marked in each file).
