#!/usr/bin/env bash
# Fetch the authors' benchmark harness at the commit the paper measured.
#
# umiswing/test_flashmask has no license file, so this repository does not redistribute it.
# The Modal images run the same commands (scripts/run_on_modal.py, HARNESS_COMMIT); run
# this locally only for scripts/test_fast_sparsity.py. Fetching by full commit id lets git
# verify the content.
#
#   scripts/fetch_harness.sh [DEST]     # default: third_party/test_flashmask (git-ignored)
set -euo pipefail
COMMIT=5003ea867f74f066735f658120227bf9e08fbb1a
DEST="${1:-$(dirname "$0")/../third_party/test_flashmask}"
if [[ -d "$DEST/.git" && "$(git -C "$DEST" rev-parse HEAD)" == "$COMMIT" ]]; then
  echo "harness already at $COMMIT in $DEST"; exit 0
fi
rm -rf "$DEST"
git init -q "$DEST"
git -C "$DEST" fetch -q --depth 1 https://github.com/umiswing/test_flashmask.git "$COMMIT"
git -C "$DEST" -c advice.detachedHead=false checkout -q FETCH_HEAD
test "$(git -C "$DEST" rev-parse HEAD)" == "$COMMIT"
echo "harness at $COMMIT in $DEST"
