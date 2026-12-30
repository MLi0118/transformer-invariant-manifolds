#!/usr/bin/env bash
# Install Lean and build the paper's library at the pinned commit. Needs internet; no GPU.
set -euo pipefail
cd "$(dirname "$0")"
get() { python -c "import yaml; print(yaml.safe_load(open('config.yaml'))['$1'])"; }
REPO=$(get repo); COMMIT=$(get commit)
export PATH="$PATH:$HOME/.elan/bin"
if ! command -v lake >/dev/null; then
  curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
fi
[ -d "$REPO/.git" ] || git clone https://github.com/YuanheZ/lean-stat-learning-theory "$REPO"
cd "$REPO"
git checkout -q "$COMMIT"
lake exe cache get          # prebuilt Mathlib; compiling it yourself takes many hours
lake build
echo "Lean library ready."
