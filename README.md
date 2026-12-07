# Reproducing FlashMask-3 on one H100 (arXiv 2610.17901)

Reproduction of the single-GPU kernel claims of **FlashMask-3: Efficient and Expressive
Mask-Aware Distributed Attention** (Wang et al., NeurIPS 2026) for the NeurIPS 2026 x ML
Intern Repro Hackathon.

## Verdict

<!-- VERDICT:START -->
No measurement yet. Verdict rules are committed and self-tested.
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
