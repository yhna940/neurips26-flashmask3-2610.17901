#!/usr/bin/env bash
# Reproduce the single-GPU FlashMask-3 claims (Table 6, Table 7, Figure 5) on one Modal H100.
#
#   ./reproduce.sh            # run every benchmark on Modal, then write REPORT.md
#   ./reproduce.sh --check    # no GPU: rules self-test, paper numbers, redaction, generated files
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--check" ]]; then
  python3 -m py_compile scripts/*.py explainer/*.py kernel/*.py
  python3 scripts/make_report.py --self-test
  python3 scripts/paper_numbers.py --check
  python3 scripts/redact.py --check
  python3 kernel/sync_from_vendor.py --check
  generated=(REPORT.md README.md explainer/data.js)
  before="$(sha256sum "${generated[@]}")"
  python3 scripts/make_report.py >/dev/null
  python3 explainer/build_data.py >/dev/null
  if [[ "$(sha256sum "${generated[@]}")" != "${before}" ]]; then
    echo "REPORT.md or README.md was stale and has been regenerated; review and commit it" >&2
    exit 1
  fi
  echo "all checks passed"
  exit 0
fi

modal run scripts/run_on_modal.py "$@"
python3 scripts/redact.py
python3 scripts/make_report.py
python3 explainer/build_data.py
