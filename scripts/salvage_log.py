#!/usr/bin/env python3
"""Recover finished cells from a run whose local client lost its connection.

`modal run` streams every container's stdout to the local log, so the `CELL` lines of a
run that was cut off are complete records even when the function never returned. This
writes the cells of one method and the given sequence lengths, plus the `META` line of
the container that produced them (picked by a key=value that only that container's META
has), into a results JSON next to the others. scripts/make_report.py merges every JSON in
results/nvidia_h100_80gb_hbm3/ by method.

    python scripts/salvage_log.py logs/h100/bench_b1_interrupted.log --method flex \
        --seqs 8192 32768 --meta torch=2.8.0+cu128 --out results/nvidia_h100_80gb_hbm3/flex_b1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log")
    ap.add_argument("--method", required=True)
    ap.add_argument("--seqs", type=int, nargs="+", required=True)
    ap.add_argument("--meta", required=True, help="key=value identifying the container's META line")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key, value = args.meta.split("=", 1)
    lines = Path(args.log).read_text(encoding="utf-8").splitlines()
    metas = [json.loads(l[5:]) for l in lines if l.startswith("META ")]
    match = [m for m in metas if str(m.get(key)) == value]
    if len(match) != 1:
        sys.exit(f"{len(match)} META lines have {key}={value}; need exactly one")
    cells = [json.loads(l[5:]) for l in lines if l.startswith("CELL ")]
    cells = [c for c in cells if c["method"] == args.method and c["seq_len"] in args.seqs]
    meta = {**match[0], "method": args.method, "salvaged_from": Path(args.log).name,
            "note": "run interrupted by a lost local network connection; only these complete cells are kept",
            "seq_lens": args.seqs}
    Path(args.out).write_text(json.dumps({"meta": meta, "cells": cells}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(cells)} cells to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
