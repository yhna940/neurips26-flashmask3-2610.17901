#!/usr/bin/env python3
"""Check scripts/fast_sparsity.py against the harness's own flashmask_block_sparsity.

The original function is taken verbatim from the harness's benchmark_flashmask.py (by
AST, so PaddlePaddle is not needed) and run on a minimal stand-in for paddle tensors.
Inputs: random column-wise bounds of every layout the function accepts (1, 2, or 4
bounds, causal or not, one mask head or one per query head), plus real masks exported
by `fm_bench.py export-masks` when a masks.npz path is given.

    python scripts/test_fast_sparsity.py [masks.npz]
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fast_sparsity import flashmask_block_sparsity as fast  # noqa: E402


class FakeTensor:
    """The few paddle.Tensor methods the original function calls."""

    def __init__(self, a):
        self.a = np.asarray(a)
        self.shape = list(self.a.shape)

    def split(self, n, axis=-1):
        return [FakeTensor(x) for x in np.split(self.a, n, axis=axis)]

    def squeeze(self, axis):
        return FakeTensor(np.squeeze(self.a, axis=axis))

    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return self.a


def original():
    path = ROOT / "third_party" / "test_flashmask" / "benchmark_flashmask.py"
    if not path.exists():
        sys.exit("run scripts/fetch_harness.sh first (the authors' harness is not redistributed)")
    src = path.read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "flashmask_block_sparsity")
    ns = {"np": np}
    exec(compile(ast.Module([fn], []), "flashmask_block_sparsity", "exec"), ns)  # noqa: S102 - pinned harness code
    return ns["flashmask_block_sparsity"]


def random_bounds(rng, B, Hm, S, nb, causal):
    lo = rng.integers(0, S + 1, size=(B, Hm, S, 1))
    if nb == 1:
        return np.maximum(lo, np.arange(S).reshape(1, 1, S, 1)) if causal else lo
    hi = lo + rng.integers(0, S + 1, size=lo.shape)
    out = [np.minimum(lo, S), np.minimum(hi, S)]
    if nb == 4:
        a = rng.integers(0, S + 1, size=lo.shape)
        out += [a, np.minimum(a + rng.integers(0, S, size=lo.shape), S)]
    return np.concatenate(out, axis=-1).astype(np.int32)


def main() -> int:
    orig = original()
    rng = np.random.default_rng(0)
    n = bad = 0
    for S in (256, 1024, 2048):
        for nb, causal in ((1, True), (2, True), (2, False), (4, False)):
            for Hm, H in ((1, 4), (4, 4)):
                for trial in range(3):
                    B = 2
                    fm = random_bounds(rng, B, Hm, S, nb, causal)
                    want = orig(causal, FakeTensor(fm), B, H, H, S, S)
                    got = fast(causal, fm, B, H, H, S, S)
                    n += 1
                    if want != got:
                        bad += 1
                        print(f"MISMATCH S={S} nb={nb} causal={causal} Hm={Hm}: {want} vs {got}")
    for causal in (True, False):
        n += 1
        if orig(causal, None, 2, 4, 4, 1024, 1024) != fast(causal, None, 2, 4, 4, 1024, 1024):
            bad += 1
    if len(sys.argv) > 1:
        z = np.load(sys.argv[1])
        for key in z.files:
            if not key.endswith("|startend"):
                continue
            fm = z[key]
            causal = bool(z[key.replace("|startend", "|causal")])
            S = fm.shape[2]
            n += 1
            if orig(causal, FakeTensor(fm), 1, 32, 32, S, S) != fast(causal, fm, 1, 32, 32, S, S):
                bad += 1
                print(f"MISMATCH on exported mask {key}")
    print(f"{n - bad}/{n} cases equal")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
