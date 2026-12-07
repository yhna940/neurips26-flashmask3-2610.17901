#!/usr/bin/env python3
"""Remove personal data from logs and results before they are published.

The hackathon requires every log to be public, and the submission form flags
home folders, e-mail addresses, and tokens. Benchmarks and tracebacks write
absolute paths into logs and JSON results, so this script rewrites them:

- this project's absolute path (and its old monorepo path) -> `.`
- the home folder (`/home/<user>`, `/Users/<user>`) -> `~`
- Modal workspace names in app URLs -> `<workspace>`
- e-mail addresses -> `<email>`
- Hugging Face and Modal tokens -> `<token>`

Usage:
    python scripts/redact.py          # rewrite logs/, results/, and REPORT.md in place
    python scripts/redact.py --check  # scan every tracked text file; exit 1 on a hit
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repository root
PROJECT = ROOT.name.removeprefix("neurips26-")  # e.g. flashbob-2609.24089

RULES: list[tuple[re.Pattern[str], str]] = [
    # Any absolute path that ends in this project's folder, including the old
    # monorepo layout (`.../neurips26-repro/<project>`).
    (re.compile(r"/(?:home|Users)/[^\s\"'`:]*?/(?:neurips26-)?" + re.escape(PROJECT) + r"(?=[/\s\"'`:]|$)"), "."),
    (re.compile(r"/(?:home|Users)/[^/\s\"'`:]+"), "~"),
    (re.compile(r"(modal\.com/apps/)[^/\s]+"), r"\1<workspace>"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<email>"),
    (re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|a[ks]-[A-Za-z0-9]{16,})\b"), "<token>"),
]

# Addresses that are part of vendored licenses or package metadata, not personal data.
EMAIL_ALLOW = re.compile(r"noreply@|@users\.noreply\.github\.com|@example\.(?:com|org)")

REWRITE_DIRS = ("logs", "results")
REWRITE_FILES = ("REPORT.md",)
TEXT_SUFFIXES = {".log", ".json", ".csv", ".md", ".txt", ".py", ".sh", ".toml", ".cu", ".cpp", ".c", ".tex"}


def redact(text: str) -> str:
    for pattern, repl in RULES:
        if repl == "<email>":
            text = pattern.sub(lambda m: m.group(0) if EMAIL_ALLOW.search(m.group(0)) else repl, text)
        else:
            text = pattern.sub(repl, text)
    return text


def rewrite_targets() -> list[Path]:
    paths = [ROOT / name for name in REWRITE_FILES if (ROOT / name).is_file()]
    for name in REWRITE_DIRS:
        root = ROOT / name
        if root.is_dir():
            paths += [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix in TEXT_SUFFIXES]
    return paths


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / p for p in out.decode().split("\0") if p and not p.endswith("uv.lock")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report hits in tracked files without rewriting")
    args = parser.parse_args()

    hits = 0
    for path in tracked_files() if args.check else rewrite_targets():
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES or path.name == "redact.py":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        clean = redact(text)
        if clean == text:
            continue
        hits += 1
        rel = path.relative_to(ROOT)
        if args.check:
            print(f"personal data: {rel}")
        else:
            path.write_text(clean, encoding="utf-8")
            print(f"redacted: {rel}")
    if args.check:
        print(f"{hits} file(s) need redaction" if hits else "clean")
        return 1 if hits else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
