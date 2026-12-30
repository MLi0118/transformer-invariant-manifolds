# Experiment 1: which part of the task file helps the prover, and can it spot a false goal?

Part II of the notes reports that structured task files cut first-attempt failure from about 70% to about 15%, and
that the worst failures were goals that were simply false. This code tests both on the paper's own Lean library
with open-weight models.

## Run it

```bash
pip install -r requirements.txt
bash setup.sh                 # Lean + the library at a pinned commit (internet, no GPU)
python -m pytest -q           # checker tests on a tiny library, no GPU

bash run.sh pilot.yaml        # 30 theorems: do this first
bash run.sh                   # full run
```

Every stage resumes, so rerun the same command after an interruption. Results land in `workdir/report/`
(`workdir/pilot/report/` for the pilot): start with `summary.md`.

**Look at two numbers in the pilot before the full run**
1. "original proofs accepted by the checker" should be above 80%.
2. Pass rates should not all be near zero. If they are, the model is too weak to show any effect. Change `models`,
   or set `bins` to the short proofs only.

## Hardware

- Set `tensor_parallel` per model in the config to the number of GPUs it should span. The 7B/8B provers fit on one
  24 GB card. Qwen3-32B has about 64 GB of weights, so it needs one 80 GB+ card (set `tensor_parallel: 1`) or several
  smaller ones. It is also the `helper`; put a smaller model there if you must.
- Lean checking runs on CPU. Each worker loads Mathlib and needs several GB of RAM: set `lean.workers` to match.
- `generate.py` prints the minutes left as it goes. Use the pilot's timing to size the full run.

## Main arm

200 theorems, 8 samples each, in four prompts:

| condition | lemma pointers | English proof plan |
|---|---|---|
| statement | no | no |
| pointers | yes | no |
| plan | no | yes |
| both | yes | yes |

- **Every prompt** has the statement, the file's `open`/`variable` lines and the project definitions the statement uses.
- **Pointers** are the project lemmas the original proof used, signatures only. This is the ideal version of what a human
  would list, so it measures the best case.
- **Plans** are written by the helper model from the original proof. A plan is rejected if it contains a Lean name from that
  proof; otherwise the plan condition would contain hidden pointers.
- **Passing** means Lean accepts the proof in the theorem's original position with the target itself out of scope, no
  `sorry`, and only the three standard axioms.

## False-goal arm

Statements are changed in three ways: a hypothesis is dropped, a constant is halved, or the inequality is reversed. A changed
statement may still be true, so it is used **only if Lean accepts a proof of its negation**. Each false goal is paired with
its true original, and each is asked with a neutral prompt and with a warning that goals may be wrong.

## Limits

- Certified false goals lean towards ones with an easy counterexample, so detection here is likely optimistic. Look at
  `uncertified.jsonl` and add hand proofs (see `manual_disproofs/`) to widen the set.
- One shot per sample with no compiler feedback. The paper used an interactive agent, so compare the size of the drop
  between conditions, not absolute rates.
- The library has been public since February 2026. For any model released later, a high pass rate may be memory.
- The older provers were trained on earlier Lean versions, so some failures will be outdated syntax. `message` in
  `prove_results_*.jsonl` shows Lean's first error for each sample.
- The pinned commit also contains modules added after the paper's first version (such as `HansonWright` and `RMT`). Use
  `tasks.names_file` to restrict the pool.

## Files

`leansrc.py` reads Lean source; `lean.py` compiles candidates; `tasks.py` builds and validates the pool; `prompts.py` has all
prompt text; `generate.py` runs vLLM; `prover.py` and `falsegoals.py` are the two arms; `analyze.py` writes the report.
