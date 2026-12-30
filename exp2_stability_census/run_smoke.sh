#!/usr/bin/env bash
# Offline end-to-end check on random toy models. About a minute on a CPU.
set -euo pipefail
cd "$(dirname "$0")"
[ -d toy ] || python tests/make_toy.py toy
bash run.sh config_smoke.yaml smoke
