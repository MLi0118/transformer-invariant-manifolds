#!/usr/bin/env bash
# One process per visible GPU, then the report. Finished networks are skipped, failed ones are retried.
#   bash run.sh [config.yaml] [results]
set -uo pipefail
cd "$(dirname "$0")" || exit 1
CONFIG=${1:-config.yaml}; OUT=${2:-results}
mkdir -p "${OUT:?}"
rm -f "${OUT:?}"/*.claim "${OUT:?}"/*.error      # markers left by an interrupted or failed run
N=$(python -c "import torch; print(max(1, torch.cuda.device_count()))") || exit 1
echo "$N process(es)"
pids=(); bad=0
for ((i = 0; i < N; i++)); do
  DEV=$(python -c "import os; v=os.environ.get('CUDA_VISIBLE_DEVICES'); print(v.split(',')[$i] if v else $i)")
  CUDA_VISIBLE_DEVICES=$DEV python -m census.run --config "$CONFIG" --out "$OUT" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || bad=1; done
[ $bad = 0 ] || echo "Some networks failed: see $OUT/*.error. The report covers the finished ones."
python -m census.analyze --results "$OUT" --out "${OUT}_report"
