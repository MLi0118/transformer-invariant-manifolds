#!/usr/bin/env bash
# Full grid on every visible GPU, then the report. Safe to rerun: finished settings are skipped.
set -euo pipefail
cd "$(dirname "$0")"
CONFIG=${1:-config.yaml}; OUT=${2:-results}
N=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
pids=()
for ((i = 0; i < N; i++)); do
  CUDA_VISIBLE_DEVICES=$(python -c "import os,sys; v=os.environ.get('CUDA_VISIBLE_DEVICES'); print(v.split(',')[$i] if v else $i)") \
    python -m critrad.run --config "$CONFIG" --out "$OUT" --shard "$i/$N" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
python -m critrad.analyze --results "$OUT" --out "${OUT}_report"
