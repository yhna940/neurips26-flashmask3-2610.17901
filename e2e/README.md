# FlashMask-3 end to end: packed long-context training

Not part of the paper reproduction. This measures what the packaged kernel does inside a
real training step, at the request of the Kernel Hub maintainers.

`flashmask3_e2e.py` runs on one H100 80GB (PyTorch 2.14.1+cu130, kernels 0.19.3). The
FlashMask-3 kernel is a `kernel-builder` 0.19.1 build of commit `924fabd` (`main`,
`torch214-cu130`, `dirty: false`), loaded with `get_local_kernel` through
`FLASHMASK3_KERNEL_DIR`. FA3 is `kernels-community/flash-attn3`; Flex is
`torch.compile(flex_attention)`. Raw numbers: `results/flashmask3_e2e.json`.

```bash
FLASHMASK3_KERNEL_DIR=path/to/kernel python e2e/flashmask3_e2e.py --out e2e/results
```

## Setup

- Model: a Qwen3-1.7B-shaped decoder written in the script (28 layers, d 2048, 16 query and 8
  KV heads, head dim 128, SwiGLU 6144, QK-norm, RoPE 1e6, vocab 151,936, tied embeddings;
  1.72B parameters), random init, bfloat16 weights, fused AdamW. Only the attention call
  differs between arms.
- Document packing: FineWeb-Edu sample-10BT documents tokenized with the Qwen3 tokenizer
  (mean 1,064, median 638, p90 1,991 tokens), packed into S-token sequences, causal within each
  document, positions reset per document. 64K tokens per optimizer step: 8 x 8K, or 2 x 32K with
  per-layer activation checkpointing. Median of 5 steps after 2 warm-up.
- Shared-prompt RL batch (GRPO-style): 48 groups, each one prompt (256-2,048 tokens) and 8
  completions (lognormal, median 1,024, clipped to 64-3,072); a completion attends to the prompt
  and itself; loss on completion tokens. FlashMask-3 and Flex take this mask on the packed group
  directly (one LTS bound per key column). FA3 varlen can't express it in one call, so it gets
  the usual workaround: the prompt repeated before each completion. Both layouts are bin-packed
  (first-fit decreasing) into 32K sequences.

## Results

Document packing, seconds per 64K-token step

| S | FA3 varlen | FlashMask-3 | Flex | FA3 causal, no document mask (not equivalent) |
|---:|---:|---:|---:|---:|
| 8,192 (9 docs/seq) | 2.014 | 2.032 | 2.106 | 2.233 |
| 32,768 (33 docs/seq) | 2.384 | 2.354 | 2.470 | 3.875 |

One attention layer, forward and backward on the same mask (ms): 8K 0.84 / 0.66 / 0.72 / 1.82;
32K 2.96 / 2.85 / 3.32 / 25.3.

Shared-prompt RL batch (48 groups, 460K completion tokens)

| | FlashMask-3 | Flex | FA3 varlen, prompt repeated |
|---|---:|---:|---:|
| tokens processed | 517K | 517K | 917K |
| seconds per pass | 22.06 | 23.62 | 34.16 |

Correctness: against an fp32 dense reference (S=4096, 7 real documents, GQA 16/8) all three
kernels give dq, dk, dv about 0.25% relative L2. Loss over 7 steps stays within 2e-4 of FA3
varlen. First micro-batch gradients differ from FA3 varlen by 3-4% for both FlashMask-3 and
Flex (FA3 against itself on a rerun: 0.7-1.6%; bfloat16, different accumulation order). Mean
completion loss in the RL batch: 12.34078 / 12.34083 / 12.34074. The build passes the 12 tests in
`kernel/tests`.

## Reading

- Plain document packing: no step-level gain over FA3 varlen (0.99x at 8K, 1.01x at 32K), even
  though the FlashMask-3 call itself is 1.04-1.28x faster; attention is a small share of the
  step at these document lengths. 1.04-1.05x over Flex.
- Shared-prompt RL batch: 1.55x over FA3 varlen, because the prompt is processed once instead of
  8 times, and 1.07x over Flex, which expresses the same mask.
