# Experiment 2: does the critical radius predict real network error?

The least-squares theory in Part I of the notes says prediction error is governed by the squared critical
radius. This code estimates that radius for real networks, trains the same networks by least squares, and
compares the two.

## Run it

```bash
pip install -r requirements.txt          # install the torch build that matches your CUDA version first
python -m pytest -q                      # seconds
bash run.sh config_smoke.yaml smoke      # small end-to-end check, runs on CPU

# time and memory-check the most expensive setting before committing to the grid
python -m critrad.run --config config.yaml --out results --only transformer_d16_w32_n8192_t0

bash run.sh                              # full grid, one process per visible GPU, then the report
```

Reruns skip finished settings. Read `results_report/summary.md` first, then the three figures.
Every row is in `results_report/all_settings.csv`.

## What it does

1. **Teacher.** Draw a random network f* from the class and rescale its output to unit empirical norm, so the
   model is well specified.
2. **Complexity.** For each noise draw w, use gradient ascent to maximise `Z_g * min(1, delta/|g|_n)`, where
   `g = f - f*` and `Z_g = mean(w * g)`. This is the supremum over the localized **star hull** of the shifted class.
   Networks are not star-shaped and the theory needs that; the star hull contains the class and is star-shaped.
3. **Radius.** Pool every visited network over all delta, then solve `G(delta) = delta^2 / (2 sigma)` by bisection.
   Both signs of w are run because the Lean statement uses the absolute value of the process.
4. **Error.** Fit `y = f* + sigma w` by least squares on fresh noise and record `|fhat - f*|_n^2`.
5. **Compare.** Report error / radius^2 and how it drifts with n, width and sigma.

## Checks built in

- **Linear control.** Its radius and error have closed forms. The report stops trusting itself if either is off by over 5%.
- **Convergence.** Rows are dropped from section 3 if the squared radius still grew over 5% in the last quarter of ascent.
- **Theory applies.** The proof only uses that fhat beats f* on the training data, so each fit is checked for that.

## What would count against the theory being useful here

A clear drift in error / radius^2 with n or width that survives more ascent steps and restarts.

## Limits

- Ascent can miss the true supremum, so the radius is a lower-bound **estimate**, not a certified bound.
- Because of the star hull, `G(delta)/delta` is non-increasing by construction. This code does not test whether raw
  network classes behave as if star-shaped.
- With far more parameters than samples, any class gives radius 2 sigma and error sigma^2, hence a ratio of 1/4
  for a trivial reason. Look at the rows with large n and small width.
- Teachers are random networks. Structured teachers may behave differently; `make_teacher` in `models.py` is the
  place to change that.

## Grid size

Parameter counts (width 8 / 16 / 32): MLP 217 / 561 / 1633; transformer 601 / 2225 / 8545. Sample sizes run from 512 to 8192, so the grid
covers both sides of parameters = samples.

Per network setting: 8 radii x 10 draws x 2 signs x 2 restarts = 320 ascent runs, plus 20 draws x 2 noise levels x
2 restarts = 80 fits. The grid has 105 settings (90 network, 15 linear), all batched `max_parallel` at a time.
