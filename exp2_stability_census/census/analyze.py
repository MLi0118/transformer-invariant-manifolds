"""Tables, figures and a summary.     python -m census.analyze --results results --out report"""
import argparse
import glob
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"small": "#257de0", "medium": "#f47230", "reference": "#00b894"}
MARK = {"small": "o", "medium": "s", "reference": "^"}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "axes.titlesize": 10, "axes.titlelocation": "left"})
med = lambda x: float(np.median(x))


def load(folder):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "*.json")))]
    if not recs:
        raise SystemExit(f"no result files in {folder}")
    rows = []
    for r in recs:
        s, p, t = r["stability"], r["path"], r["theorem6"]
        row = dict(run=r["run"], size=r["size"], step=r["step"], d=r["d"], L=r["L"], hf_gap=r["hf_gap"], residual=s["residual"],
                   pca_variance=r["pca_variance"], growth=med(s["growth"]), reach=med(p["reach"]),
                   predicted_gain=med(p["predicted_gain"]), actual_gain=med([g[-1] for g in p["gain"]]),
                   local_error_at_prompt=med([e[-1] for e in p["error"]]), relative_change=med([g[-1] for g in p["relative_change"]]),
                   first_token_outlier=med(t["first_token_outlier"]))
        for k, v in s.items():
            if k.startswith(("q_", "typical")):
                row[k] = med(v)
                row["below1_" + k] = float(np.mean(np.array(v) < 1))
                if not k.startswith("q_pca"):
                    row["rel_" + k] = med(np.array(v) / np.array(s["growth"]))
        for ref in ("from_first", "skip_first"):
            o = t[ref]
            for k in ("omega_ratio", "rho_ratio", "layers_growing", "layers_shrinking"):
                row[f"{ref}_{k}"] = med(o[k])
            for k in ("lam_bound", "lam_seen"):
                row[f"{ref}_{k}_ok"] = o[k]["share_below_1"]
                row[f"{ref}_{k}_min"] = o[k]["min"] if o[k]["min"] is not None else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    last = df.groupby("run").step.transform("max")
    df["final"] = df.step.isna() | (df.step == last)
    df["group"] = np.where(df["size"] == "reference", df.run, df["size"])       # reference networks are listed one by one
    return recs, df


def ms(x, f="{:.3g}"):
    x = np.asarray(x, float)
    return f.format(np.mean(x)) + (f" ± {f.format(np.std(x, ddof=1))}" if len(x) > 1 else "")


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else np.nan


def link(df, x, y, B=2000):
    """Correlation of log x and log y over training, inside runs, with an interval from resampling whole runs."""
    d = df[df.step.notna()].assign(lx=lambda q: np.log(q[x]), ly=lambda q: np.log(q[y]))
    groups = []
    for _, g in d.groupby("run"):
        if len(g) > 2:
            groups.append(np.stack([g.lx - g.lx.mean(), g.ly - g.ly.mean()]))
    if len(groups) < 3:
        return None
    f = lambda gs: corr(*np.concatenate(gs, 1))
    rng = np.random.default_rng(0)
    bs = [f([groups[i] for i in rng.integers(len(groups), size=len(groups))]) for _ in range(B)]
    return (f(groups), *np.nanpercentile(bs, [2.5, 97.5]), len(groups))


def summary(recs, df):
    ns = [int(c.split("_")[-1]) for c in df.columns if c.startswith("q_full_")]
    fin, runs = df[df.final], df[df.step.notna()]
    L = ["# Stability census: results", "",
         f"{len(df)} networks from {df.run.nunique()} runs. Networks of one run are not independent, so every spread below is over RUNS.",
         f"Largest gap to the Hugging Face forward pass {df.hf_gap.max():.1e}; largest eigenvalue residual {df.residual.max():.1e}.", ""]
    if df.residual.max() > 1e-2:
        L += ["**WARNING: some norms did not converge. Raise lanczos_steps.**", ""]
    L += ["## 1. Contraction or expansion at consensus (final checkpoints)", "",
          "Mean ± SD over runs of the per-network median over anchors. `largest` is the worst-case stretch in the full centered",
          "space, `random` the root-mean-square stretch of a random perturbation, `paper` the paper's q^P. A `relative` stretch is",
          "divided by the growth of the token itself; below 1 means disagreement shrinks compared with token size.", "",
          "| networks | runs | n | largest | paper q^P | random | relative largest | relative random | anchors with largest < 1, % | with random < 1, % |", "|---" * 10 + "|"]
    for size, g in fin[fin["size"] != "reference"].groupby("size", sort=False):
        for n in ns:
            L.append(f"| {size} | {len(g)} | {n} | {ms(g[f'q_full_{n}'])} | {ms(g[f'q_pca_{n}'])} | {ms(g[f'typical_{n}'])} | "
                     f"{ms(g[f'rel_q_full_{n}'])} | {ms(g[f'rel_typical_{n}'])} | {ms(100*g[f'below1_q_full_{n}'], '{:.0f}')} | {ms(100*g[f'below1_typical_{n}'], '{:.0f}')} |")
    for _, g in fin[fin["size"] == "reference"].iterrows():
        n = ns[0]
        L.append(f"| {g.run} | 1 | {n} | {g[f'q_full_{n}']:.3g} | {g[f'q_pca_{n}']:.3g} | {g[f'typical_{n}']:.3g} | {g[f'rel_q_full_{n}']:.3g} | "
                 f"{g[f'rel_typical_{n}']:.3g} | {100*g[f'below1_q_full_{n}']:.0f} | {100*g[f'below1_typical_{n}']:.0f} |")
    L += ["", "## 2. Is it a property of the trained model, or of the seed?", "",
          "Spread of log2(stretch). `seeds` = SD over runs at the final step. `training` = SD over steps of the run average.",
          "If `seeds` is as large as `training`, the number says little about the trained model.", "",
          "| networks | quantity | seeds | training | seeds / training |", "|---|---|---|---|---|"]
    verdict = []
    for size, g in runs.groupby("size", sort=False):
        for k, label in ((f"q_full_{ns[0]}", "largest"), (f"typical_{ns[0]}", "random"), (f"q_pca_{ns[0]}", "paper q^P")):
            t = g.assign(v=np.log2(g[k])).pivot_table(index="step", columns="run", values="v").dropna()
            if t.shape[1] < 2 or len(t) < 2:
                continue
            a, b = t.iloc[-1].std(ddof=1), t.mean(axis=1).std(ddof=1)
            L.append(f"| {size} | {label}, n = {ns[0]} | {a:.2f} | {b:.2f} | {a/b:.2f} |")
            verdict.append((size, label, a / b))
    L += ["", "## 3. Does stability at consensus say anything about real prompts?", "",
          "Start at the consensus state nearest to a real prompt and move toward the prompt: t = 0 to t = 1. `reach` is the largest t",
          "up to which the local prediction is within the tolerance. A small reach means real prompts are far outside the region where",
          "the derivative at consensus applies.", "",
          "| networks | reach t | predicted stretch of the prompt's disagreement | actual | error of the local prediction at t = 1 | change of relative distance to consensus |", "|---" * 6 + "|"]
    for size, g in fin.groupby("group", sort=False):
        L.append(f"| {size} | {ms(g.reach)} | {ms(g.predicted_gain)} | {ms(g.actual_gain)} | {ms(100*g.local_error_at_prompt, '{:.0f}')}% | {ms(g.relative_change)} |")
    df["predicted_relative"] = df.predicted_gain / df.growth
    L += ["", "Inside runs, over training (each run centered; intervals resample runs):", ""]
    for x, y, text in (("predicted_gain", "actual_gain", "predicted vs actual stretch"),
                       ("predicted_relative", "relative_change", "predicted relative stretch vs change of relative distance")):
        c = link(df, x, y)
        L.append(f"- {text}: " + ("too few runs" if c is None else f"correlation {c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}] over {c[3]} runs"))
    L += ["", "## 4. The hypotheses of Theorem 6 (final checkpoints)", "",
          "`R grows` = share of layers where the lower bound on token size can increase at all; elsewhere (H2) fails for every lambda.",
          "`bound` = share of (layer, prompt) pairs where the operator-norm form of (H2) holds with lambda < 1. `seen` = the same for",
          "the smallest lambda consistent with the actual motion. The theorem needs `bound` = 100%. `token 1 left out` uses token 2 as",
          "the reference; it is descriptive and not covered by the theorem.", "",
          "| networks | reference | R grows, % | bound, % | smallest bound | seen, % | omega_L / omega_0 | rho_L / rho_0 | token 1 size / median |", "|---" * 9 + "|"]
    for size, g in fin.groupby("group", sort=False):
        for ref, label in (("from_first", "token 1"), ("skip_first", "token 1 left out")):
            L.append(f"| {size} | {label} | {ms(100*g[f'{ref}_layers_growing'], '{:.0f}')} | {ms(100*g[f'{ref}_lam_bound_ok'], '{:.0f}')} | "
                     f"{g[f'{ref}_lam_bound_min'].min():.3g} | {ms(100*g[f'{ref}_lam_seen_ok'], '{:.0f}')} | {ms(g[f'{ref}_omega_ratio'])} | "
                     f"{ms(g[f'{ref}_rho_ratio'])} | {ms(g.first_token_outlier)} |")
    L += ["", "## Verdict", ""]
    for size, g in fin[fin["size"] != "reference"].groupby("size", sort=False):
        q = g[f"q_full_{ns[0]}"]
        side = "all runs contract" if (q < 1).all() else "all runs have an expanding direction" if (q > 1).all() else "runs disagree"
        L.append(f"- {size}: {side} at n = {ns[0]} (median anchor, full centered space); local prediction reaches t = {g.reach.mean():.2g} of the way to a real prompt.")
    for size, label, x in verdict:
        if x >= 1:
            L.append(f"- {size}, {label}: seeds differ as much as training steps do ({x:.2f}), so it is not a stable property of training.")
    return "\n".join(L + [""])


def fig_training(df, path):
    ns = [int(c.split("_")[-1]) for c in df.columns if c.startswith("q_full_")]
    ns, d = [ns[0]] + ([ns[-1]] if len(ns) > 1 else []), df[df.step.notna()]
    if not len(d):
        return
    fig, ax = plt.subplots(2, len(ns), figsize=(3.7 * len(ns), 5.6), sharex=True, sharey="row", squeeze=False)
    for j, n in enumerate(ns):
        for i, (k, lab) in enumerate((("q_full", "largest stretch"), ("typical", "random stretch"))):
            x = ax[i][j]
            for size, g in d.groupby("size", sort=False):
                for m, (_, r) in enumerate(g.groupby("run")):
                    r = r.sort_values("step")
                    x.plot(r.step.clip(lower=10), r[f"{k}_{n}"], color=COLOR[size], lw=1.3, alpha=0.75, marker=MARK[size], ms=3.5,
                           label=f"GPT-2 {size}, one line per seed" if m == 0 else None)
            x.axhline(1, color=SOFT, lw=1, ls=(0, (4, 3)))
            x.set_xscale("log"); x.set_yscale("log")
            if i == 0:
                x.set_title(f"n = {n} tokens")
            else:
                x.set_xlabel("training step (0 drawn at 10)")
            if j == 0:
                x.set_ylabel(lab)
    fig.legend(*ax[0][0].get_legend_handles_labels(), loc="lower center", ncols=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)


def fig_path(recs, df, path):
    final = {(r.run, r.step if r.step == r.step else None) for r in df[df.final].itertuples()}
    rs = [r for r in recs if (r["run"], r["step"]) in final and r["size"] != "reference"] or recs
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.6))
    for size in dict.fromkeys(r["size"] for r in rs):
        g = [r for r in rs if r["size"] == size]
        t = np.array(g[0]["path"]["t"])
        for x, f in ((ax[0], lambda r: np.median(r["path"]["error"], 0)),
                     (ax[1], lambda r: np.median(np.array(r["path"]["gain"]) / np.array(r["path"]["predicted_gain"])[:, None], 0))):
            y = np.stack([f(r) for r in g])
            x.plot(t, y.mean(0), color=COLOR[size], lw=2, marker=MARK[size], ms=5, mec="white", label=size)
            x.fill_between(t, y.min(0), y.max(0), color=COLOR[size], alpha=0.15, lw=0)
    ax[0].axhline(0.1, color=SOFT, lw=1, ls=(0, (4, 3))); ax[1].axhline(1, color=SOFT, lw=1, ls=(0, (4, 3)))
    ax[0].set(xscale="log", yscale="log", title="Error of the local prediction", ylabel="relative error (dashed: 10%)")
    ax[1].set(xscale="log", title="Actual / predicted stretch", ylabel="ratio (dashed: exact)"); ax[1].set_ylim(bottom=0)
    for x in ax:
        x.set_xlabel("t: 0 = consensus, 1 = real prompt")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncols=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)


def fig_link(df, path):
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    for size, g in df.groupby("size", sort=False):
        for fin, q in g.groupby("final"):
            ax.scatter(q.predicted_gain, q.actual_gain, s=34, marker=MARK[size], facecolor=COLOR[size] if fin else "white",
                       edgecolor="white" if fin else COLOR[size], linewidth=0.8 if fin else 1, zorder=3 if fin else 2,
                       label=f"{size}, " + ("final" if fin else "earlier steps"))
    v = np.concatenate([df.predicted_gain, df.actual_gain]); lim = [v.min() * 0.7, v.max() * 1.4]
    ax.plot(lim, lim, color=SOFT, lw=1, zorder=1)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="stretch predicted at consensus", ylabel="actual stretch on real prompts",
           title="One point per network (line: equal)")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncols=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); ap.add_argument("--out", default="report")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    recs, df = load(a.results)
    text = summary(recs, df)
    df.to_csv(os.path.join(a.out, "networks.csv"), index=False)
    open(os.path.join(a.out, "summary.md"), "w").write(text)
    fig_training(df, os.path.join(a.out, "training.png")); fig_path(recs, df, os.path.join(a.out, "path.png"))
    fig_link(df, os.path.join(a.out, "prediction.png"))
    print(text)


if __name__ == "__main__":
    main()
