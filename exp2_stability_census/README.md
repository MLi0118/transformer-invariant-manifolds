# Experiment 2: does stability at consensus say anything about real prompts?

The paper classifies two checkpoints, which it rightly calls two models and not 24 confirmations. This code measures 127
networks: ten independent GPT-2 training runs (5 small, 5 medium, different seeds) at 12 training steps each, plus seven
reference models including the paper's two.

## Run it

```bash
pip install -r requirements.txt          # install the torch build for your CUDA version first
python -m pytest -q                      # seconds, CPU, offline
bash run_smoke.sh                        # end-to-end on random toy models, CPU, offline

python -m census.source                  # checks that every checkpoint exists, without downloading weights

# the most expensive network: use it to see time and memory first
python -m census.run --only arwen_step400000

bash run.sh                              # all networks, one process per visible GPU, then the report
```

Rerunning continues where it stopped. Read `results_report/summary.md`, then the three figures. `networks.csv` has one row per network.

**Run `census.source` before anything else.** If a repository name is wrong or has moved, it says so there.

**Downloads.** Only weights are fetched, and each checkpoint is deleted after use (`keep_downloads: false`), so disk use stays
small. The total traffic is large, so a fast connection helps. If Hugging Face limits you, set `HF_TOKEN`.

## What is measured

1. **Stability at consensus**, at 50 anchors and prompt lengths 12, 64 and 256: the largest stretch of a disagreement in the full
   centered space, the stretch of a random disagreement, and the paper's q^P (r = 16). Each is also given relative to the growth of
   the token itself, because the next normalization only sees relative size.
2. **Seed or training?** Spread across seeds compared with spread over training.
3. **The path to a real prompt.** Start at the consensus state nearest to the prompt and move toward it. The report gives how far the
   local prediction holds and how it compares with what happens at the prompt itself.
4. **Theorem 6.** For every layer: whether the lower bound on token size can grow, the smallest lambda allowed by (H2), and the
   smallest lambda consistent with what the tokens really did.

## What would count against the approach

- Seeds differ as much as training steps do: the number is not a property of the trained model.
- The local prediction fails close to consensus, and the predicted stretch does not follow the actual one across networks.

## Limits

- The worst-case stretch can exceed 1 while typical disagreements shrink. Read `largest` and `random` together.
- The operator-norm bound in part 4 is pessimistic by design. A failure of `bound` does not show that tokens separate; compare `seen`.
- The first token often has an unusually large norm in GPT-2 style models. Part 4 therefore repeats everything without it, which the
  theorem does not cover.
- Networks of one run are not independent. All spreads and intervals are over runs, and there are only five per size.
- Real prompts come from WikiText (TinyStories for the TinyStories models), not from the paper's templates.
- Only GPT-2 and GPT-Neo models work. Rotary models such as Pythia need different formulas.
