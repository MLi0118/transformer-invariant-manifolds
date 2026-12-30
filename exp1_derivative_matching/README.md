# Experiment 1: why are the fitted derivatives wrong, and can they be fixed?

In the paper the fitted transverse derivative is, in median, no closer to the true one than zero is. This code splits that
error into its sources and tests whether fitting derivatives together with trajectories closes the gap.

## Run it

```bash
pip install -r requirements.txt          # install the torch build for your CUDA version first
python -m pytest -q                      # seconds, CPU, offline
bash run_smoke.sh                        # end-to-end on random toy models, CPU, offline

# the most expensive job: use it to see time and memory before the full grid
python -m dermatch.run --only gpt2-small_r128_s0

bash run.sh                              # all 33 jobs, one process per visible GPU, then the report
```

Rerunning continues where it stopped. Read `results_report/summary.md`, then `ladder.png` and `tradeoff.png`.

## The idea

At a consensus state the true layer acts on a disagreement H as `(H + S H B) D`, which has the paper's form (12) with
`A = D` and `K = B D`. A whole stack is then `H -> sum_j S^j H C_j`, so the true and the fitted derivative can be compared
exactly, coefficient by coefficient. That lets each source of error be switched on separately:

| row in the report | what it isolates |
|---|---|
| true derivative, projected at every layer | dropping the d - r discarded coordinates between layers |
| free coefficients for each anchor | whether the r-dimensional form can represent the derivative at one anchor at all |
| shared, matched layer by layer | one set of coefficients for all anchors, closed-form fit |
| shared, derivative loss only | the best shared coefficients found for the derivative, ignoring trajectories |
| trajectory fit (paper) | the paper's sparse regression |
| trajectory + states near consensus | the same regression, with extra data near consensus |
| joint loss, lambda from validation | trajectory loss + lambda x derivative loss |

`ratio` = median delta / q^P. The paper's situation is a ratio of about 1 or more.

## Safeguards

- Test anchors, validation anchors and training anchors share no token id. Prompt families are split as in the paper.
- Lambda is chosen on validation data, and may cost at most 10% validation rollout error (`joint.rollout_slack`).
- Our forward pass is compared with Hugging Face for every job. At full dimension the projected derivative must be exact.
- The report warns if any training run ended with a clearly higher loss than it started with.

## What the outcomes mean

- **Joint ratio well below 1 at small rollout cost:** the gap was in the training objective, and Corollary 5 becomes usable.
- **`derivative loss only` stays near 1:** one set of coefficients cannot fit all anchors. The model needs terms that depend more
  on the state; no loss weighting will help.
- **`projected` is large but `free coefficients` is small:** the projection is not the obstacle by itself.

## Limits

- **The prompts are not the paper's.** The built-in ones copy its style (30 families, 12 tokens). To use the originals, set
  `prompts_file` to a JSONL file with `family` and `text`. Until then expect numbers near, not equal to, the paper's tables.
- `free coefficients for each anchor` and `derivative loss only` come from gradient descent, so they are upper bounds on the
  best possible error.
- The joint fits zero small coefficients gradually (`joint.threshold`), and are usually less sparse than the paper's fit.
- Only GPT-2 and GPT-Neo models work: the formulas need sequential pre-LayerNorm blocks with positions added at the embedding.
