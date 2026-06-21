#!/usr/bin/env bash
# One-time, self-contained setup of the pinned llm-d-router clone that the
# evaluator builds against. The clone is THIRD-PARTY and lives next to the
# skydiscover repo (a sibling, NOT inside it) -- it is the only thing not already
# in this repo. This script reproduces it from artifacts committed here:
#   * clone llm-d-router (read-only) and pin commit 48b7dffe
#   * apply clock-seam.patch  (routes the plugin's time reads through an injectable clock)
#   * drop in simclock.go     (the seam's new file -- untracked upstream, so NOT in the patch)
# Nothing is ever pushed to llm-d-router. Multi-arch / OS-portable: uses `git` and
# (later) `go` from PATH, so it works on macOS arm64/amd64 and Linux.
#
# Usage (from this directory):   ./setup_clone.sh
# Then run the evaluator:        python evaluator.py strategy_las.go
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Sibling of the skydiscover repo root (matches evaluator.py CLONE and sim/go.mod replace).
CLONE="$(cd "$HERE/../../../.." && pwd)/llm-d-router"
PKG="pkg/epp/framework/plugins/flowcontrol/fairness/program-aware"
PIN=48b7dffe
REPO=https://github.com/llm-d/llm-d-router.git

if [ ! -d "$CLONE/.git" ]; then
  echo ">> cloning $REPO -> $CLONE"
  git clone "$REPO" "$CLONE"
else
  echo ">> clone already present at $CLONE (HEAD $(git -C "$CLONE" rev-parse --short HEAD))"
fi

# Ensure HEAD is the pinned commit. Skip if already there so an applied patch is
# kept (re-runs stay idempotent). A plain `git clone` lands on the default branch,
# so this is what moves an existing clone onto the pin.
if [ "$(git -C "$CLONE" rev-parse HEAD 2>/dev/null)" != "$(git -C "$CLONE" rev-parse "$PIN^{commit}" 2>/dev/null)" ]; then
  echo ">> checking out pin $PIN"
  git -C "$CLONE" checkout "$PIN"
else
  echo ">> already at pin $PIN"
fi

# Apply the clock seam only if it isn't applied yet (idempotent re-runs).
if git -C "$CLONE" apply --check "$HERE/clock-seam.patch" 2>/dev/null; then
  echo ">> applying clock-seam.patch"
  git -C "$CLONE" apply "$HERE/clock-seam.patch"
else
  echo ">> clock-seam.patch already applied (skipping)"
fi

echo ">> installing simclock.go (the seam's new file)"
cp "$HERE/simclock.go" "$CLONE/$PKG/simclock.go"

echo "OK: clone ready at $CLONE @ $(git -C "$CLONE" rev-parse --short HEAD)"
echo "    next: python evaluator.py strategy_las.go   (set GO_BIN=\$(which go) if 'go' isn't on PATH)"