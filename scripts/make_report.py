#!/usr/bin/env python3
"""Judge the FlashMask-3 claims against our H100 measurements and write REPORT.md.

The verdict rules below were written and committed before the first H100 measurement.
`--self-test` applies them to the authors' own published numbers (extracted by
scripts/paper_numbers.py), which must come out `verified`, and checks that the paper's
summary statistics can be recomputed from its per-cell numbers.

Verdict words, used the same way in README, REPORT, and the explainer page:
- verified:       the claim holds at the strength the paper states (bar given per claim).
- consistent:     the claim's direction holds, but not at the stated strength.
- not consistent: the claim's direction does not hold on our measurements.
- inconclusive:   too few cells could be measured to judge.

Metric. As in the paper, a cell's throughput is fwd+bwd TFLOPs/s, where each method's
harness counts FLOPs as density * 4 * eta * B * H * S^2 * D with its own block density,
and a (seq, mask) cell is the mean over the document samples measured for it.

Usage:
    python scripts/make_report.py              # write REPORT.md and README sections
    python scripts/make_report.py --self-test  # rules on the paper's numbers; exit 1 on failure
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "results" / "paper" / "paper_numbers.json"
RESULTS = ROOT / "results" / "nvidia_h100_80gb_hbm3"
REPORT = ROOT / "REPORT.md"
README = ROOT / "README.md"

SEQS = ["8K", "32K", "128K"]
SEQ_TOKENS = {"4K": 4096, "8K": 8192, "32K": 32768, "64K": 65536, "128K": 131072}
FIG5_MASKS = [
    "Full", "Causal", "Sliding Window", "Causal Document Mask", "Document Mask",
    "Share Question Mask", "Global Sliding Window", "Causal Blockwise Mask",
    "Prefix LM Document Mask", "Prefix LM Causal Mask", "QK-sparse Mask", "Random Eviction Mask",
]
FA3_MASKS = ["Full", "Causal", "Sliding Window", "Causal Document Mask", "Document Mask"]
BASELINES = {"flashmask": "FlashMask", "flex": "FlexAttention", "magi": "MagiAttention"}
NAMES = {**BASELINES, "flashmask3": "FlashMask-3", "fa3": "FlashAttention-3"}
ORDER = ["verified", "consistent", "inconclusive", "not consistent"]

# ---------------------------------------------------------------------------------------
# Thresholds of the verdict rules. Fixed before measuring; do not change to fit a result.
FIG5_MIN_COVERAGE = 0.75      # share of planned cells that must be measured
FIG5_KEEP_GAIN = 0.75         # verified: geomean gain >= 75% of the paper's geomean gain
FIG5_MIN_WIN_SHARE = 0.90     # verified: FlashMask-3 >= baseline in >= 90% of cells
T6_BAND = 0.07                # Table 6: |ratio_ours - ratio_paper| <= 0.07 counts as a match
T6_MIN_MATCH = 12             # verified: >= 12 of 15 cells match ...
T6_LONG_FLOOR = 0.85          # ... and every 128K ratio to FA3 is >= 0.85
T7_BAND = 0.10                # Table 7: |ratio_ours - ratio_paper| <= 0.10 counts as a match
T7_MIN_MATCH = 12             # verified: >= 12 of 15 match and FlashMask-3 faster in all 15
T7_MIN_WINS_CONSISTENT = 14   # consistent: FlashMask-3 faster in >= 14 of 15
# ---------------------------------------------------------------------------------------

# The hackathon submission form accepts only verified / falsified / inconclusive. This map,
# added on 2026-12-08 after the measurements, translates the overall verdict for the form. It
# changes no threshold and never moves a verdict up: "consistent" (direction holds, stated
# strength not reached) is not "verified", and it is not "falsified" either.
FORM_VERDICT = {"verified": "verified", "consistent": "inconclusive",
                "inconclusive": "inconclusive", "not consistent": "falsified"}

# ---------------------------------------------------------------------------------------
# ADDED AFTER THE MEASUREMENTS (2026-12-12), not pre-registered. The hackathon's claim list
# names one claim for this paper, which the rules above do not test as such: in Table 6, on
# Sliding Window, Causal Document and Document masks at 8K, 32K and 128K, FlashMask-3 has
# higher fwd+bwd throughput than both FlexAttention and MagiAttention in all 9 settings, by
# more than the summed std. CARD_* judges exactly that claim, on the numbers already
# measured (no new run), and the form verdict is taken from it. The pre-registered overall
# verdict above is unchanged and still reported.
CARD_MASKS = ["Sliding Window", "Causal Document Mask", "Document Mask"]
CARD_BASELINES = ["flex", "magi"]
# ---------------------------------------------------------------------------------------


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def worst(verdicts: list[str]) -> str:
    return max(verdicts, key=ORDER.index)


def fig5_cells(baseline: str) -> list[tuple[str, str]]:
    # The paper's geomean over MagiAttention excludes Random Eviction (Section 4.1).
    return [(s, m) for s in SEQS for m in FIG5_MASKS
            if not (baseline == "magi" and m == "Random Eviction Mask")]


def judge_fig5(tf: dict[tuple[str, str, str], float], baseline: str, paper_gain: float) -> dict:
    """Figure 5 / abstract: FlashMask-3 improves fwd+bwd TFLOPs/s over `baseline`.

    Cells: 12 masks x {8K, 32K, 128K} (33 for MagiAttention, without Random Eviction).
    r = TFLOPs(FlashMask-3) / TFLOPs(baseline) per cell; gain = geomean(r) - 1.
    - inconclusive   if fewer than 75% of the cells have both numbers;
    - verified       if gain >= 0.75 * paper gain and r >= 1 in >= 90% of measured cells;
    - consistent     if gain > 0 otherwise;
    - not consistent if gain <= 0.
    The abstract's range (min and max of r - 1) is reported next to the paper's, not judged.
    """
    planned = fig5_cells(baseline)
    ratios = {c: tf[("flashmask3",) + c] / tf[(baseline,) + c]
              for c in planned if ("flashmask3",) + c in tf and (baseline,) + c in tf}
    out = {"baseline": baseline, "planned": len(planned), "measured": len(ratios), "paper_gain": paper_gain}
    if len(ratios) < FIG5_MIN_COVERAGE * len(planned):
        return {**out, "verdict": "inconclusive"}
    r = list(ratios.values())
    gain = geomean(r) - 1
    win_share = sum(x >= 1 for x in r) / len(r)
    if gain >= FIG5_KEEP_GAIN * paper_gain and win_share >= FIG5_MIN_WIN_SHARE:
        verdict = "verified"
    elif gain > 0:
        verdict = "consistent"
    else:
        verdict = "not consistent"
    return {**out, "verdict": verdict, "gain": gain, "min": min(r) - 1, "max": max(r) - 1,
            "win_share": win_share, "ratios": {f"{s} {m}": x for (s, m), x in ratios.items()}}


def judge_table6(ours: dict[tuple[str, str], float], paper: dict[tuple[str, str], float]) -> dict:
    """Table 6: the cost of FlashMask-3's general mask representation versus FA3.

    q = TFLOPs(FlashMask-3) / TFLOPs(FA3) per (seq, mask) on the five FA3 masks.
    A cell matches when |q_ours - q_paper| <= 0.07.
    - inconclusive   if fewer than 12 of the 15 cells were measured;
    - verified       if >= 12 of 15 cells match and every 128K q is >= 0.85;
    - consistent     if the mean 128K q is >= 0.85 otherwise (cheap at long context);
    - not consistent if the mean 128K q is < 0.85.
    """
    cells = [(s, m) for s in SEQS for m in FA3_MASKS]
    have = [c for c in cells if c in ours]
    out = {"planned": len(cells), "measured": len(have)}
    if len(have) < T6_MIN_MATCH or not all((("128K", m) in ours) for m in FA3_MASKS):
        return {**out, "verdict": "inconclusive"}
    matches = sum(abs(ours[c] - paper[c]) <= T6_BAND for c in have)
    long_q = [ours[("128K", m)] for m in FA3_MASKS]
    if matches >= T6_MIN_MATCH and min(long_q) >= T6_LONG_FLOOR:
        verdict = "verified"
    elif statistics.mean(long_q) >= T6_LONG_FLOOR:
        verdict = "consistent"
    else:
        verdict = "not consistent"
    return {**out, "verdict": verdict, "matches": matches, "min_128k": min(long_q),
            "mean_128k": statistics.mean(long_q)}


def judge_table7(ours: dict[tuple[str, str], float], paper: dict[tuple[str, str], float]) -> dict:
    """Table 7 (forward only): FlashMask-3 versus the original FlashMask kernel.

    p = fwd TFLOPs(FlashMask) / fwd TFLOPs(FlashMask-3) per (seq, mask), as printed in
    the paper. A cell matches when |p_ours - p_paper| <= 0.10; FlashMask-3 wins when p < 1.
    - inconclusive   if fewer than 12 of the 15 cells were measured;
    - verified       if >= 12 of 15 cells match and FlashMask-3 wins all 15;
    - consistent     if FlashMask-3 wins >= 14 of 15 otherwise;
    - not consistent otherwise.
    The third column (an FA3-style Hopper port without the KV Index Generator) has no
    released code, so it is reported as not testable and is not part of this verdict.
    """
    cells = [(s, m) for s in SEQS for m in FA3_MASKS]
    have = [c for c in cells if c in ours]
    out = {"planned": len(cells), "measured": len(have)}
    if len(have) < T7_MIN_MATCH:
        return {**out, "verdict": "inconclusive"}
    matches = sum(abs(ours[c] - paper[c]) <= T7_BAND for c in have)
    wins = sum(ours[c] < 1 for c in have)
    if matches >= T7_MIN_MATCH and wins == len(cells):
        verdict = "verified"
    elif wins >= T7_MIN_WINS_CONSISTENT:
        verdict = "consistent"
    else:
        verdict = "not consistent"
    return {**out, "verdict": verdict, "matches": matches, "wins": wins}


# ------------------------------------------------------------------ data loading


def judge_card(agg: dict[tuple[str, str, str], dict]) -> dict:
    """The claim list's claim (added after measurement, see CARD_*).

    agg maps (method, seq, mask) to {"total_tflops", "total_tflops_std"}.
    - verified        if in all 9 cells FlashMask-3's mean exceeds each baseline's mean by
                      more than the two stds summed;
    - not consistent  if FlashMask-3 is behind either baseline in any cell;
    - consistent      otherwise (ahead everywhere, but not always by more than the stds);
    - inconclusive    if any of the 9 cells is missing.
    """
    cells, wins, clear = [], 0, 0
    for s in SEQS:
        for m in CARD_MASKS:
            keys = [("flashmask3", s, m), *((b, s, m) for b in CARD_BASELINES)]
            if not all(k in agg for k in keys):
                return {"cells": cells, "verdict": "inconclusive"}
            f = agg[("flashmask3", s, m)]
            row = {"seq": s, "mask": m, "flashmask3": (f["total_tflops"], f["total_tflops_std"])}
            ahead = margin = True
            for b in CARD_BASELINES:
                o = agg[(b, s, m)]
                row[b] = (o["total_tflops"], o["total_tflops_std"])
                ahead &= f["total_tflops"] > o["total_tflops"]
                margin &= f["total_tflops"] - o["total_tflops"] > f["total_tflops_std"] + o["total_tflops_std"]
            row["ahead"], row["clear"] = ahead, margin
            wins += ahead
            clear += margin
            cells.append(row)
    n = len(cells)
    verdict = "verified" if clear == n else "not consistent" if wins < n else "consistent"
    return {"cells": cells, "wins": wins, "clear": clear, "n": n, "verdict": verdict}


def paper_card_agg(paper: dict) -> dict[tuple[str, str, str], dict]:
    return {(meth, r["seq"], r["mask"]): {"total_tflops": r[meth]["mean"], "total_tflops_std": r[meth]["std"]}
            for r in paper["table6"] for meth in ("flashmask3", *CARD_BASELINES)}


def load_paper() -> dict:
    return json.loads(PAPER.read_text())


def paper_views(paper: dict) -> dict:
    """The paper's numbers in the same shapes the judges take."""
    fig = {(c["method"], c["seq"], c["mask"]): c["tflops"] for c in paper["fig9"]}
    t6 = {(r["seq"], r["mask"]): r["flashmask3"]["mean"] / r["fa3"]["mean"] for r in paper["table6"]}
    t7 = {(r["seq"], r["mask"]): r["flashmask"]["mean"] / r["flashmask3"]["mean"] for r in paper["table7"]}
    gains = {r["baseline"]: r["mean_pct"] / 100 for r in paper["table4"] if r["scope"] == "All"}
    return {"fig": fig, "t6": t6, "t7": t7, "gains": gains}


def seq_label(tokens: int) -> str:
    return next(k for k, v in SEQ_TOKENS.items() if v == tokens)


def load_ours() -> dict | None:
    """Per (method, seq, mask): mean over measured samples of TFLOPs/s and times."""
    files = sorted(RESULTS.glob("*.json")) if RESULTS.is_dir() else []
    if not files:
        return None
    runs = [json.loads(f.read_text()) for f in files]
    ok = [c for run in runs for c in run["cells"] if c.get("status") == "ok"]
    # FA3 has no block density of its own: give each FA3 cell the density FlashMask-3's
    # harness computed for the same (S, mask, sample), as the paper's Table 6 does.
    fm3_density = {(c["seq_len"], c["mask"], c["sample"]): c["density"] for c in ok if c["method"] == "flashmask3"}
    for c in ok:
        if c["method"] == "fa3" and c.get("density") is None:
            d = fm3_density.get((c["seq_len"], c["mask"], c["sample"]))
            if d is not None:
                f = 4.0 * c["batch"] * c["heads"] * c["seq_len"] ** 2 * c["head_dim"] * d
                c.update(density=d, fwd_tflops=f / c["fwd_ms"] / 1e9,
                         total_tflops=3.5 * f / (c["fwd_ms"] + c["bwd_ms"]) / 1e9)
    per: dict[tuple[str, str, str], list[dict]] = {}
    for c in ok:
        if c.get("total_tflops") is None:
            continue
        per.setdefault((c["method"], seq_label(c["seq_len"]), c["mask"]), []).append(c)
    agg = {}
    for key, cs in per.items():
        agg[key] = {
            "n": len(cs),
            "total_tflops": statistics.mean(c["total_tflops"] for c in cs),
            "total_tflops_std": statistics.pstdev(c["total_tflops"] for c in cs),
            "fwd_tflops": statistics.mean(c["fwd_tflops"] for c in cs),
            "fwd_tflops_std": statistics.pstdev(c["fwd_tflops"] for c in cs),
            "total_ms": statistics.mean(c["fwd_ms"] + c["bwd_ms"] for c in cs),
            "fwd_ms": statistics.mean(c["fwd_ms"] for c in cs),
            "density": statistics.mean(c["density"] for c in cs),
        }
    return {"runs": [r["meta"] for r in runs], "files": [f.name for f in files],
            "agg": agg, "failed": [c for r in runs for c in r["cells"] if c.get("status") != "ok"]}


def our_views(ours: dict, explicit: bool = True) -> dict:
    """Our numbers in the shapes the judges take.

    explicit=True: Tables 6 and 7 use `flashmask3_explicit` for Full and Causal, i.e. the
    FlashMask-3 kernel run with bounds that mask nothing. Without bounds Paddle sends Full
    and Causal to FA3, which is what Figure 5 uses (paper, Appendix D.4) but not what
    Tables 6 and 7 compare. explicit=False keeps the FA3 dispatch (reported alongside).
    """
    agg = ours["agg"]
    fig = {k: v["total_tflops"] for k, v in agg.items()}

    def fm3(s: str, m: str) -> dict | None:
        if explicit and m in ("Full", "Causal") and ("flashmask3_explicit", s, m) in agg:
            return agg[("flashmask3_explicit", s, m)]
        return agg.get(("flashmask3", s, m))

    # FA3 has no mask density of its own: its TFLOPs use FlashMask-3's density for the
    # same cell, so the ratio to FlashMask-3 is a ratio of times.
    t6 = {(s, m): agg[("fa3", s, m)]["total_ms"] / fm3(s, m)["total_ms"]
          for (meth, s, m) in agg if meth == "fa3" and fm3(s, m)}
    t7 = {(s, m): agg[("flashmask", s, m)]["fwd_tflops"] / fm3(s, m)["fwd_tflops"]
          for (meth, s, m) in agg if meth == "flashmask" and m in FA3_MASKS and fm3(s, m)}
    # Time-based Figure 5 ratios: the same FLOP numerator for both methods.
    time_ratio = {(b, s, m): agg[(b, s, m)]["total_ms"] / agg[("flashmask3", s, m)]["total_ms"]
                  for (b, s, m) in agg if b in BASELINES and ("flashmask3", s, m) in agg}
    return {"fig": fig, "t6": t6, "t7": t7, "time_ratio": time_ratio}


def judge_all(fig: dict, t6: dict, t7: dict, paper: dict) -> dict:
    pv = paper_views(paper)
    f5 = {b: judge_fig5(fig, b, pv["gains"][b]) for b in BASELINES}
    j6 = judge_table6(t6, pv["t6"])
    j7 = judge_table7(t7, pv["t7"])
    return {"fig5": f5, "table6": j6, "table7": j7,
            "overall": worst([*(v["verdict"] for v in f5.values()), j6["verdict"], j7["verdict"]])}


# ------------------------------------------------------------------ self-test


def self_test() -> int:
    paper = load_paper()
    pv = paper_views(paper)
    failures = []

    # 1. Table 4 is recomputable from Figure 9 (geomean of per-cell ratios over 8K/32K/128K).
    #    Figure 9 prints whole TFLOPs, so allow 0.3 pp on the mean and 0.6 pp on min/max.
    scopes = {"All": SEQS, "8K": ["8K"], "128K": ["128K"]}
    for row in paper["table4"]:
        b = row["baseline"]
        r = [pv["fig"][("flashmask3", s, m)] / pv["fig"][(b, s, m)]
             for s in scopes[row["scope"]] for m in FIG5_MASKS
             if not (b == "magi" and m == "Random Eviction Mask")]
        got = {"mean_pct": 100 * (geomean(r) - 1), "min_pct": 100 * (min(r) - 1), "max_pct": 100 * (max(r) - 1)}
        for k, tol in (("mean_pct", 0.3), ("min_pct", 0.6), ("max_pct", 0.6)):
            if abs(got[k] - row[k]) > tol:
                failures.append(f"Table 4 {b} {row['scope']} {k}: recomputed {got[k]:.2f}, printed {row[k]}")

    # 2. Printed ratios in Tables 6 and 7 follow from the printed means.
    for row in paper["table6"]:
        for meth in ("flashmask3", "flex", "magi"):
            q = row[meth]["mean"] / row["fa3"]["mean"]
            if abs(q - row[meth]["ratio_printed"]) > 0.006:
                failures.append(f"Table 6 {row['seq']} {row['mask']} {meth}: {q:.3f} vs {row[meth]['ratio_printed']}")
    for row in paper["table7"]:
        for meth in ("flashmask", "hopper_port"):
            p = row[meth]["mean"] / row["flashmask3"]["mean"]
            if abs(p - row[meth]["ratio_printed"]) > 0.006:
                failures.append(f"Table 7 {row['seq']} {row['mask']} {meth}: {p:.3f} vs {row[meth]['ratio_printed']}")

    # 3. Every rule passes the authors' own numbers.
    j = judge_all(pv["fig"], pv["t6"], pv["t7"], paper)
    for name, res in [*(("fig5 " + b, v) for b, v in j["fig5"].items()), ("table6", j["table6"]), ("table7", j["table7"])]:
        if res["verdict"] != "verified":
            failures.append(f"rule {name} gives '{res['verdict']}' on the paper's own numbers: {res}")

    # 4. The rules can fail: a 10% slower FlashMask-3 everywhere must not be verified.
    slow = {k: v * (0.9 if k[0] == "flashmask3" else 1.0) for k, v in pv["fig"].items()}
    if judge_fig5(slow, "magi", pv["gains"]["magi"])["verdict"] == "verified":
        failures.append("Figure 5 rule verifies a FlashMask-3 that is 10% slower than published")
    if judge_table6({k: v - 0.15 for k, v in pv["t6"].items()}, pv["t6"])["verdict"] == "verified":
        failures.append("Table 6 rule verifies ratios 0.15 below the paper")

    card = judge_card(paper_card_agg(paper))
    if card["verdict"] != "verified":
        failures.append(f"claim-list rule gives '{card['verdict']}' on the paper's own numbers")
    slow6 = {k: ({**v, "total_tflops": v["total_tflops"] * 0.7} if k[0] == "flashmask3" else v)
             for k, v in paper_card_agg(paper).items()}
    if judge_card(slow6)["verdict"] == "verified":
        failures.append("claim-list rule verifies a FlashMask-3 that is 30% slower than published")

    for f in failures:
        print("FAIL", f)
    print(f"self-test: {len(failures)} failure(s)")
    return 1 if failures else 0


# ------------------------------------------------------------------ report


def fmt_pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def render(paper: dict, ours: dict | None) -> tuple[str, dict[str, str]]:
    pv = paper_views(paper)
    lines = ["# Report: FlashMask-3 (arXiv 2610.17901) on one H100", "",
             "Generated by `scripts/make_report.py` from `results/`. Do not edit by hand.", ""]
    sections: dict[str, str] = {}
    if ours is None:
        lines += ["No H100 measurement has been committed yet; the verdict rules are in "
                  "`scripts/make_report.py` and pass `--self-test` on the paper's own numbers.", ""]
        sections["VERDICT"] = "No measurement yet. Verdict rules are committed and self-tested."
        return "\n".join(lines), sections
    ov = our_views(ours)
    j = judge_all(ov["fig"], ov["t6"], ov["t7"], paper)
    od = our_views(ours, explicit=False)
    jd = judge_all(od["fig"], od["t6"], od["t7"], paper)

    card = judge_card(ours["agg"])
    pcard = {(c["seq"], c["mask"]): c for c in judge_card(paper_card_agg(paper))["cells"]}
    lines += ["## Verdict", "",
              f"**On the hackathon form: {FORM_VERDICT[card['verdict']]}**, judged on the claim list's claim for "
              f"this paper (Table 6: FlashMask-3 ahead of FlexAttention and MagiAttention by more than the summed "
              f"std in all 9 Sliding Window / Causal Document / Document settings): {card['clear']}/{card['n']} cells. "
              "That check was added on 2026-12-12, after the measurements, from numbers already measured; see "
              "\"Decisions made after the first measurement\" in REPORT.md.", "",
              f"**Pre-registered overall: {j['overall']}** (the weakest of the claims below, by the rules committed "
              "before the first measurement; unchanged).", "",
              "| Claim | Paper | Ours | Verdict |", "|---|---|---|---|",
              f"| Claim list (added after measurement): FlashMask-3 > FlexAttention and MagiAttention by more than "
              f"the summed std, 9 settings | 9/9 | {card['clear']}/{card['n']} | {card['verdict']} |"]
    for b, res in j["fig5"].items():
        ours_txt = (f"{fmt_pct(res['gain'])} (range {fmt_pct(res['min'])} to {fmt_pct(res['max'])}, "
                    f"{res['measured']}/{res['planned']} cells)") if "gain" in res else f"{res['measured']}/{res['planned']} cells"
        paper_row = next(r for r in paper["table4"] if r["baseline"] == b and r["scope"] == "All")
        lines.append(f"| Fig. 5: FlashMask-3 vs {BASELINES[b]}, geomean fwd+bwd TFLOPs/s gain | "
                     f"+{paper_row['mean_pct']}% (range +{paper_row['min_pct']}% to +{paper_row['max_pct']}%) | "
                     f"{ours_txt} | {res['verdict']} |")
    t6, t7 = j["table6"], j["table7"]
    lines.append(f"| Table 6: FlashMask-3 / FA3 within 0.07 of the paper, 128K ratio >= 0.85 | 15/15 | "
                 f"{t6.get('matches', '-')}/{t6['measured']} matched, 128K min {t6.get('min_128k', float('nan')):.2f} | {t6['verdict']} |")
    lines.append(f"| Table 7: FlashMask / FlashMask-3 forward within 0.10, FlashMask-3 faster | 15/15 | "
                 f"{t7.get('matches', '-')}/{t7['measured']} matched, {t7.get('wins', '-')} wins | {t7['verdict']} |")
    lines.append("| Table 7: FA3-style Hopper port column | published | no released code | not testable |")
    lines.append(f"| Supplementary: Tables 6 / 7 with Full and Causal sent to FA3 (no bounds) | - | "
                 f"{jd['table6'].get('matches', '-')}/15 and {jd['table7'].get('matches', '-')}/15 matched | "
                 f"{jd['table6']['verdict']} / {jd['table7']['verdict']} |")
    lines.append("")
    sections["VERDICT"] = "\n".join(lines[lines.index("## Verdict") + 2:])

    lines += ["## Claim list check: Table 6, FlashMask-3 vs FlexAttention and MagiAttention (added after measurement)", "",
              "fwd+bwd TFLOPs/s, mean ± std over the mask samples of each cell (Sliding Window has one sample, "
              "so its std is 0). A cell passes when FlashMask-3 leads each baseline by more than the two stds summed.", "",
              "| Seq | Mask | FlashMask-3 ours / paper | FlexAttention ours / paper | MagiAttention ours / paper | "
              "vs Flex ours / paper | Pass |", "|---|---|---|---|---|---|---|"]
    for c in card["cells"]:
        pc = pcard[(c["seq"], c["mask"])]
        cols = [f"{c[m][0]:.1f} ± {c[m][1]:.1f} / {pc[m][0]:.1f} ± {pc[m][1]:.1f}" for m in ("flashmask3", "flex", "magi")]
        lines.append(f"| {c['seq']} | {c['mask']} | " + " | ".join(cols) +
                     f" | {c['flashmask3'][0] / c['flex'][0]:.2f}x / {pc['flashmask3'][0] / pc['flex'][0]:.2f}x | "
                     + ("yes" if c["clear"] else "no") + " |")
    lines.append("")

    # Figure 5 per-cell table.
    lines += ["## Figure 5 cells (fwd+bwd TFLOPs/s, ours / paper)", "",
              "| Seq | Mask | " + " | ".join(NAMES[m] for m in ["flashmask", "flex", "magi", "flashmask3"]) + " |",
              "|---|---|---|---|---|---|"]
    for s in SEQS:
        for m in FIG5_MASKS:
            row = []
            for meth in ["flashmask", "flex", "magi", "flashmask3"]:
                a = ours["agg"].get((meth, s, m))
                p = pv["fig"].get((meth, s, m))
                row.append(f"{a['total_tflops']:.0f} / {p:.0f}" if a else f"- / {p:.0f}")
            lines.append(f"| {s} | {m} | " + " | ".join(row) + " |")
    lines.append("")

    # Time-based cross-check.
    lines += ["## Cross-check: speedup by time", "",
              "Each harness counts FLOPs with its own block density, so a TFLOPs ratio can differ from "
              "a time ratio. Geomean of time(baseline) / time(FlashMask-3) over the same cells:", "",
              "| Baseline | TFLOPs-based gain | Time-based gain |", "|---|---|---|"]
    for b, res in j["fig5"].items():
        tr = [ov["time_ratio"][(b, s, m)] for s, m in fig5_cells(b) if (b, s, m) in ov["time_ratio"]]
        if tr and "gain" in res:
            lines.append(f"| {BASELINES[b]} | {fmt_pct(res['gain'])} | {fmt_pct(geomean(tr) - 1)} |")
    lines.append("")

    lines += ["## Table 6: ratio to FA3 (fwd+bwd)", "", "Full and Causal use the FlashMask-3 kernel with no-op bounds; the last column "
              "sends them to FA3 as Paddle does without bounds.", "",
              "| Seq | Mask | Paper | Ours | Ours, FA3 dispatch |", "|---|---|---|---|---|"]
    for s in SEQS:
        for m in FA3_MASKS:
            o, d = ov["t6"].get((s, m)), od["t6"].get((s, m))
            lines.append(f"| {s} | {m} | {pv['t6'][(s, m)]:.2f} | "
                         + (f"{o:.2f}" if o else "-") + " | " + (f"{d:.2f}" if d and m in ("Full", "Causal") else "") + " |")
    lines.append("")
    lines += ["## Table 7: FlashMask / FlashMask-3 (forward)", "", "Full and Causal use the FlashMask-3 kernel with no-op bounds; the last column "
              "sends them to FA3 as Paddle does without bounds.", "",
              "| Seq | Mask | Paper | Ours | Ours, FA3 dispatch |", "|---|---|---|---|---|"]
    for s in SEQS:
        for m in FA3_MASKS:
            o, d = ov["t7"].get((s, m)), od["t7"].get((s, m))
            lines.append(f"| {s} | {m} | {pv['t7'][(s, m)]:.2f} | "
                         + (f"{o:.2f}" if o else "-") + " | " + (f"{d:.2f}" if d and m in ("Full", "Causal") else "") + " |")
    lines.append("")

    if ours["failed"]:
        lines += ["## Cells that did not finish", "", "| Method | Seq | Mask | Sample | Status |", "|---|---|---|---|---|"]
        for c in ours["failed"]:
            lines.append(f"| {c['method']} | {seq_label(c['seq_len'])} | {c['mask']} | {c.get('sample')} | {c.get('status')} |")
        lines.append("")
    # Supplementary: MagiAttention with the forward atomic reduction on (not judged).
    sup = [(s, m) for s in SEQS for m in FIG5_MASKS if ("magi_atomic", s, m) in ours["agg"]]
    if sup:
        lines += ["## Supplementary: MagiAttention with atomic reduction on (not judged)", "",
                  "The harness passes `disable_fwd_atomic_reduction=True` for these three masks. At 4K that gives "
                  "wrong outputs for Global Sliding Window and Random Eviction, and turning the atomic reduction on "
                  "fixes them but breaks Share Question (see the correctness table). The judged numbers use the "
                  "harness setting; this table adds the other one.", "",
                  "| Seq | Mask | Harness setting | Atomic reduction on | FlashMask-3 |", "|---|---|---|---|---|"]
        a = ours["agg"]
        for s, m in sup:
            lines.append(f"| {s} | {m} | {a[('magi', s, m)]['total_tflops']:.0f} | {a[('magi_atomic', s, m)]['total_tflops']:.0f} | "
                         f"{a[('flashmask3', s, m)]['total_tflops']:.0f} |")
        lines.append("")

    lines += ["## Decisions made after the first measurement", "",
              "- Paddle runs Full and Causal without a startend tensor on FA3 (Appendix D.4 says Figure 5 does "
              "the same). Our first run showed FlashMask-3 = FA3 on these two masks, unlike Table 6. Tables 6 "
              "and 7 compare the FlashMask-3 kernel itself, so we added `flashmask3_explicit` (bounds that mask "
              "nothing) for Full and Causal and use it there. The rules and thresholds did not change; the "
              "verdict with FA3 dispatch is reported in the Verdict table as a supplementary row.",
              "- `magi_atomic` (not judged): the harness passes `disable_fwd_atomic_reduction=True` for Share "
              "Question, Global Sliding Window, and Random Eviction; our 4K check found wrong outputs for two of "
              "them with that setting, so these three masks are also measured with the atomic reduction on.",
              f"- The hackathon submission form takes only verified, falsified, or inconclusive. On 2026-12-08, "
              f"after the measurements, the overall verdict was mapped onto it conservatively: verified stays "
              f"verified, consistent and inconclusive become inconclusive, not consistent becomes falsified "
              f"(`FORM_VERDICT`). No rule or threshold changed.",
              f"- On 2026-12-12 the submission form showed the claim list's claim for this paper, which is not the "
              f"claim our Table 6 rule tests (that rule checks the ratio to FA3; the claim list checks the lead over "
              f"FlexAttention and MagiAttention in the same table). `judge_card` was added to test that claim on the "
              f"numbers already measured, without a new run, and the author chose to take the form verdict from it: "
              f"{card['verdict']} ({card['clear']}/{card['n']} cells), so the form says {FORM_VERDICT[card['verdict']]}. "
              f"The bar is the claim's own wording (more than the summed std), and the rule is self-tested on the "
              f"paper's numbers. Caveats: it was written after seeing the data, and Sliding Window has one mask sample, "
              f"so its std is 0. The pre-registered overall verdict stays {j['overall']}.", ""]
    lines += check_section()
    lines += ["## Runs", ""] + [f"- `{f}`: {json.dumps(m, sort_keys=True)}" for f, m in zip(ours["files"], ours["runs"])] + [""]
    return "\n".join(lines), sections


def check_section() -> list[str]:
    """Correctness and mask-equivalence checks at S = 4K from logs/h100/check_*.log."""
    rows = []
    for log in sorted((ROOT / "logs" / "h100").glob("check_*.log")):
        for line in log.read_text().splitlines():
            m = re.match(r"CHECK (\w+)\s+(.+?)\s{2,}(\w.*)$", line)
            if not m or m.group(2).startswith("worst"):
                continue
            kv = dict(re.findall(r"(\w+)=([\d.]+)", m.group(3)))
            rows.append((m.group(1), m.group(2).strip(), kv))
    if not rows:
        return []
    out = ["## Correctness and mask equivalence (S = 4K, B = 1)", "",
           "Each kernel's forward output against an fp32 reference built from its own mask, and how "
           "many of the S x S mask elements the method's harness mask shares with the FlashMask "
           "harness mask (`logs/h100/check_*.log`).", "",
           "| Method | Mask | Max abs error (own mask) | Mask agreement with FlashMask | Note |", "|---|---|---|---|---|"]
    for meth, mask, kv in rows:
        err = kv.get("err_vs_own_mask", kv.get("max_abs_err", kv.get("err_vs_flashmask_mask", "")))
        note = []
        if "err_vs_own_mask_with_atomic_reduction" in kv:
            note.append(f"{kv['err_vs_own_mask_with_atomic_reduction']} with atomic reduction on")
        if "err_vs_own_mask_with_per_head_block_mask" in kv:
            note.append(f"{kv['err_vs_own_mask_with_per_head_block_mask']} with a per-head block mask")
        out.append(f"| {NAMES.get(meth, meth)} | {mask} | {err} | {kv.get('mask_agreement', '1 (same generator)' if meth in ('flashmask3', 'flashmask', 'fa3') else '')} | {'; '.join(note)} |")
    return out + [""]


def update_readme(sections: dict[str, str]) -> None:
    if not README.exists():
        return
    text = README.read_text()
    for name, body in sections.items():
        text = re.sub(rf"(<!-- {name}:START -->\n).*?(<!-- {name}:END -->)",
                      lambda m: m.group(1) + body.rstrip() + "\n" + m.group(2), text, flags=re.S)
    README.write_text(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    paper = load_paper()
    report, sections = render(paper, load_ours())
    REPORT.write_text(report + "\n")
    update_readme(sections)
    print(f"wrote {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
