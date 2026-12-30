#!/usr/bin/env bash
# The whole experiment. Every stage resumes, so rerun the same command after an interruption.
#   bash run.sh                full run
#   bash run.sh pilot.yaml     30-theorem pilot (do this first)
set -euo pipefail
cd "$(dirname "$0")"
CFG=${1:-config.yaml}
export PATH="$PATH:$HOME/.elan/bin"
get() { python -c "import yaml; c=yaml.safe_load(open('$CFG')); print($1)"; }
W=$(get "c['work']"); MODELS=$(get "' '.join(m['name'] for m in c['models'])")
step() { echo; echo "== $*"; }
gen() { python -m ablation.generate --config "$CFG" --model "$1" --prompts "$W/$2" --out "$W/$3" --n "$4"; }

step "Theorem pool";              [ -f "$W/candidates.jsonl" ] || python -m ablation.tasks build --config "$CFG"
step "Validate the checker";      python -m ablation.tasks gold --config "$CFG"
step "Write proof plans";         python -m ablation.prover plan-prompts --config "$CFG"
gen helper plan_prompts.jsonl plan_out.jsonl "$(get "c['plan_samples']")"
python -m ablation.prover plans --config "$CFG"
[ -f "$W/tasks.jsonl" ] || python -m ablation.tasks select --config "$CFG"
python -m ablation.prover prompts --config "$CFG"

step "False goals";               [ -f "$W/mutants.jsonl" ] || python -m ablation.falsegoals mutate --config "$CFG"
gen helper disproof_prompts.jsonl disproof_out.jsonl "$(get "c['false_goals']['disproof_samples']")"
[ -f "$W/false_goals.jsonl" ] || python -m ablation.falsegoals certify --config "$CFG"
python -m ablation.falsegoals prompts --config "$CFG"

for M in $MODELS; do
  step "Model $M"
  gen "$M" prove_prompts.jsonl "prove_out_$M.jsonl" "$(get "c['prover_samples']")"
  gen "$M" judge_prompts.jsonl "judge_out_$M.jsonl" "$(get "c['false_goals']['judge_samples']")"
  python -m ablation.prover check --config "$CFG" --model "$M"
done
step "Report"; python -m ablation.analyze --config "$CFG" --out "$W/report"
