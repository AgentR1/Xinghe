#!/usr/bin/env bash
# Prepare an isolated checkout. Keep the platform's torch / vLLM stack intact.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
dir=${VERL_DIR:-"$root/.deps/verl"}
rev=483b8a009ba3a97563edee3a19887e4862b8094a
if [[ $# -gt 1 || (${1:-} != "" && ${1:-} != --patch-only) ]]; then
  echo "Usage: bash scripts/setup_verl.sh [--patch-only]" >&2
  exit 2
fi
if [[ ! -e "$dir" ]]; then
  git clone --depth 1 --branch v0.9.0 https://github.com/verl-project/verl.git "$dir"
fi
cd "$dir"
if [[ ! -d .git || $(git rev-parse HEAD) != "$rev" ]]; then
  echo "Expected a dedicated veRL v0.9.0 checkout at $dir ($rev)." >&2
  exit 1
fi
patches=("$root"/patches/verl_*.patch "$root/patches/optional/forward_v1_step.patch")
if git apply --reverse --check "${patches[@]}" 2>/dev/null; then
  echo "Xinghe patches already present."
elif git diff --quiet HEAD -- verl; then
  git apply --check "${patches[@]}"
  git apply "${patches[@]}"
else
  echo "Checkout contains changes. Choose a fresh VERL_DIR." >&2
  exit 1
fi
git apply --reverse --check "${patches[@]}"
echo "Verified all Xinghe patches on $rev"
if [[ ${1:-} != --patch-only ]]; then
  python -m pip install -e . --no-deps
fi
