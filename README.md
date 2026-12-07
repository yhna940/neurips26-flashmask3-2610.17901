# Reproducing FlashMask-3 on one H100 (arXiv 2610.17901)

Reproduction of the single-GPU kernel claims of **FlashMask-3: Efficient and Expressive
Mask-Aware Distributed Attention** (Wang et al., NeurIPS 2026) for the NeurIPS 2026 x ML
Intern Repro Hackathon.

## Verdict

<!-- VERDICT:START -->
**Overall: inconclusive** (the weakest of the claims below).

| Claim | Paper | Ours | Verdict |
|---|---|---|---|
| Fig. 5: FlashMask-3 vs FlashMask, geomean fwd+bwd TFLOPs/s gain | +82.6% (range +44.9% to +140.5%) | +83.5% (range +48.7% to +142.5%, 36/36 cells) | verified |
| Fig. 5: FlashMask-3 vs FlexAttention, geomean fwd+bwd TFLOPs/s gain | +55.3% (range +33.6% to +70.5%) | +50.3% (range +23.7% to +68.0%, 36/36 cells) | verified |
| Fig. 5: FlashMask-3 vs MagiAttention, geomean fwd+bwd TFLOPs/s gain | +15.0% (range +2.0% to +44.1%) | 0/33 cells | inconclusive |
| Table 6: FlashMask-3 / FA3 within 0.07 of the paper, 128K ratio >= 0.85 | 15/15 | 8/15 matched, 128K min 0.96 | consistent |
| Table 7: FlashMask / FlashMask-3 forward within 0.10, FlashMask-3 faster | 15/15 | 15/15 matched, 15 wins | verified |
| Table 7: FA3-style Hopper port column | published | no released code | not testable |
| Supplementary: Tables 6 / 7 with Full and Causal sent to FA3 (no bounds) | - | 7/15 and 14/15 matched | consistent / verified |
<!-- VERDICT:END -->

## Claims tested

- **Figure 5 / abstract**: on one H100 across 12 structured masks, FlashMask-3 improves
  fwd+bwd TFLOPs/s over FlashMask by 45-141%, FlexAttention by 34-71%, and MagiAttention
  by 2-44% (geomean +82.6%, +55.3%, +15.0%, Table 4).
- **Table 6**: FlashMask-3 versus FlashAttention-3 on the five masks FA3 supports.
- **Table 7**: forward throughput of FlashMask-3 versus the original FlashMask kernel.

The verdict rules are in `scripts/make_report.py` and were committed before the first
measurement.

## Limitations

- Context-parallel experiments (CP 4-32, Figure 6, Table 5) and the 128-GPU 118B MoE
  end-to-end result (Table 1) need multi-node H100 clusters and are out of scope.
