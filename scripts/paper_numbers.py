#!/usr/bin/env python3
"""Extract the paper's published numbers from the arXiv PDF into results/paper/paper_numbers.json.

No number in this repository is typed by hand. This script downloads arXiv 2610.17901v1,
checks its SHA-256, and parses with poppler's `pdftotext`:

- Table 4 (FlashMask-3 improvement over baselines: min / max / mean per scope),
- Table 6 (fwd+bwd TFLOPs/s on five FA3-supported masks: FA3, FlashMask-3, FlexAttention,
  MagiAttention, mean and std, plus the printed ratio to FA3),
- Table 7 (forward TFLOPs/s: FlashMask-3, FlashMask, FA3-style Hopper port),
- Figure 9 (the per-mask bars behind Figure 5: 12 masks x {8K, 32K, 128K} x 4 methods),
  read from word bounding boxes because the bars are a chart, not a table.

Usage:
    python scripts/paper_numbers.py            # write results/paper/paper_numbers.json
    python scripts/paper_numbers.py --check    # fail if the committed JSON differs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
PDF = CACHE / "2610.17901v1.pdf"
PDF_URL = "https://arxiv.org/pdf/2610.17901v1"
PDF_SHA256 = "676b539f875bff184e2f66b30e5fa34f0d203b5c047c470d081ba2765158591e"
OUT = ROOT / "results" / "paper" / "paper_numbers.json"

# Figure 9 lists the masks top to bottom in this order (also the order of the paper's
# Section D.1.1 mask list), and inside each mask group the bars go FlashMask,
# FlexAttention, MagiAttention, FlashMask-3 from top to bottom (the legend order).
FIG9_MASKS = [
    "Full", "Causal", "Sliding Window", "Causal Document Mask", "Document Mask",
    "Share Question Mask", "Global Sliding Window", "Causal Blockwise Mask",
    "Prefix LM Document Mask", "Prefix LM Causal Mask", "QK-sparse Mask", "Random Eviction Mask",
]
FIG9_METHODS = ["flashmask", "flex", "magi", "flashmask3"]
SEQS = ["8K", "32K", "128K"]
TABLE_MASKS = {  # Table 6 / 7 row label -> mask name used everywhere else
    "Full": "Full", "Causal": "Causal", "Sliding Window": "Sliding Window",
    "Causal Document": "Causal Document Mask", "Document": "Document Mask",
}


def fetch_pdf() -> Path:
    CACHE.mkdir(exist_ok=True)
    if not PDF.exists():
        with urllib.request.urlopen(PDF_URL, timeout=120) as r:  # noqa: S310 (fixed arXiv URL)
            PDF.write_bytes(r.read())
    digest = hashlib.sha256(PDF.read_bytes()).hexdigest()
    if digest != PDF_SHA256:
        sys.exit(f"{PDF} has SHA-256 {digest}, expected {PDF_SHA256}")
    return PDF


def page_text(pdf: Path, first: int, last: int, layout: bool = True) -> str:
    cmd = ["pdftotext", "-f", str(first), "-l", str(last)] + (["-layout"] if layout else []) + [str(pdf), "-"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def find_page(pdf: Path, needle: str) -> int:
    n_pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(
        ["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout).group(1))
    for p in range(1, n_pages + 1):
        if needle in page_text(pdf, p, p):
            return p
    raise SystemExit(f"'{needle}' not found in {pdf}")


NUM = r"(\d+\.\d+)\s*±\s*(\d+\.\d+)"


def parse_table6(pdf: Path) -> list[dict]:
    p = find_page(pdf, "Table 6: Single-GPU throughput on five masks")
    text = page_text(pdf, p, p)
    rows = []
    label = "|".join(sorted(map(re.escape, TABLE_MASKS), key=len, reverse=True))
    pat = re.compile(rf"^\s*(8K|32K|128K)\s+({label})\s+{NUM}\s+{NUM}\s*\((\d\.\d\d)\)\s+{NUM}\s*\((\d\.\d\d)\)\s+{NUM}\s*\((\d\.\d\d)\)", re.M)
    for m in pat.finditer(text):
        g = m.groups()
        rows.append({
            "seq": g[0], "mask": TABLE_MASKS[g[1]],
            "fa3": {"mean": float(g[2]), "std": float(g[3])},
            "flashmask3": {"mean": float(g[4]), "std": float(g[5]), "ratio_printed": float(g[6])},
            "flex": {"mean": float(g[7]), "std": float(g[8]), "ratio_printed": float(g[9])},
            "magi": {"mean": float(g[10]), "std": float(g[11]), "ratio_printed": float(g[12])},
        })
    if len(rows) != 15:
        raise SystemExit(f"Table 6: parsed {len(rows)} rows, expected 15")
    return rows


def parse_table7(pdf: Path) -> list[dict]:
    p = find_page(pdf, "Table 7: Isolating the warp specialization")
    text = page_text(pdf, p, p)
    label = "|".join(sorted(map(re.escape, TABLE_MASKS), key=len, reverse=True))
    pat = re.compile(rf"^\s*(8K|32K|128K)\s+({label})\s+{NUM}\s+{NUM}\s*\((\d\.\d\d)\)\s+{NUM}\s*\((\d\.\d\d)\)", re.M)
    rows = []
    for m in pat.finditer(text):
        g = m.groups()
        rows.append({
            "seq": g[0], "mask": TABLE_MASKS[g[1]],
            "flashmask3": {"mean": float(g[2]), "std": float(g[3])},
            "flashmask": {"mean": float(g[4]), "std": float(g[5]), "ratio_printed": float(g[6])},
            "hopper_port": {"mean": float(g[7]), "std": float(g[8]), "ratio_printed": float(g[9])},
        })
    if len(rows) != 15:
        raise SystemExit(f"Table 7: parsed {len(rows)} rows, expected 15")
    return rows


def parse_table4(pdf: Path) -> list[dict]:
    p = find_page(pdf, "Table 4: FlashMask-3 throughput improvement")
    text = page_text(pdf, p, p)
    block = text[text.index("Table 4:"):]
    rows, baseline = [], None
    names = {"FlexAttention": "flex", "Magi-Attention": "magi", "FlashMask": "flashmask"}
    pat = re.compile(r"^\s*(FlexAttention|Magi-Attention|FlashMask)?\s*(All|8K|128K)\s+\+([\d.]+)%\s+\+([\d.]+)%\s+\+([\d.]+)%", re.M)
    for m in pat.finditer(block):
        if m.group(1):
            baseline = names[m.group(1)]
        rows.append({"baseline": baseline, "scope": m.group(2), "min_pct": float(m.group(3)),
                     "max_pct": float(m.group(4)), "mean_pct": float(m.group(5))})
        if len(rows) == 9:
            break
    if len(rows) != 9:
        raise SystemExit(f"Table 4: parsed {len(rows)} rows, expected 9")
    return rows


def parse_fig9(pdf: Path) -> list[dict]:
    p = find_page(pdf, "Figure 9: Single-device throughput across mask types")
    html = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), "-bbox", str(pdf), "-"],
                          capture_output=True, text=True, check=True).stdout
    words = [(float(x), float(y), w) for x, y, w in re.findall(
        r'xMin="([\d.]+)" yMin="([\d.]+)" xMax="[\d.]+" yMax="[\d.]+">([^<]*)</word>', html)]
    # The three panels are titled "SeqLen 8K/32K/128K"; a value belongs to the panel whose
    # title is the nearest one to its left edge.
    titles = sorted(x for x, _, w in words if w == "SeqLen")
    if len(titles) != 3:
        raise SystemExit(f"Figure 9: found {len(titles)} panel titles, expected 3")
    bounds = [(titles[0] + titles[1]) / 2, (titles[1] + titles[2]) / 2]
    values = [(x, y, w) for x, y, w in words if re.fullmatch(r"\d+±\d+(?:\.\d+)?", w)]
    cells = []
    for panel, seq in enumerate(SEQS):
        lo = bounds[panel - 1] if panel else -1e9
        hi = bounds[panel] if panel < 2 else 1e9
        col = sorted((y, w) for x, y, w in values if lo <= x < hi)
        if len(col) != 4 * len(FIG9_MASKS):
            raise SystemExit(f"Figure 9 {seq}: {len(col)} values, expected {4 * len(FIG9_MASKS)}")
        for i, mask in enumerate(FIG9_MASKS):
            group = col[4 * i: 4 * i + 4]
            # Bars of one group are ~2.4 pt apart; groups are ~11 pt apart.
            if group[-1][0] - group[0][0] > 9:
                raise SystemExit(f"Figure 9 {seq} {mask}: bars span {group[-1][0] - group[0][0]:.1f} pt")
            for method, (_, w) in zip(FIG9_METHODS, group):
                mean, std = w.split("±")
                cells.append({"seq": seq, "mask": mask, "method": method,
                              "tflops": float(mean), "std": float(std)})
    return cells


def build() -> dict:
    pdf = fetch_pdf()
    return {
        "source": {"arxiv": "2610.17901v1", "url": PDF_URL, "sha256": PDF_SHA256,
                   "parser": "scripts/paper_numbers.py (poppler pdftotext)"},
        "protocol": {
            "gpu": "NVIDIA H100 80GB SXM5", "cuda": "12.4", "cutlass": "afa177",
            "flexattention_torch": "2.8.0", "magiattention_commit": "d97b72",
            "head_dim": 128, "heads": 32, "batch": "max(floor(128K / S), 1)", "dtype": "bfloat16",
            "timing": "10 warm-up iterations, mean of 50 timed iterations, CUDA events",
            "flops": "density * 4 * eta * B * H * S^2 * D, eta_fwd=1, eta_bwd=2.5",
        },
        "table4": parse_table4(pdf),
        "table6": parse_table6(pdf),
        "table7": parse_table7(pdf),
        "fig9": parse_fig9(pdf),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = json.dumps(build(), indent=1) + "\n"
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is stale; run scripts/paper_numbers.py", file=sys.stderr)
            return 1
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
