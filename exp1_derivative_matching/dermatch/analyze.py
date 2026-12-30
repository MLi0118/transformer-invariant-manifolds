"""Tables, figures and a summary.     python -m dermatch.analyze --results results --out report"""
import argparse
import glob
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import pandas as pd

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "axes.titlesize": 10, "axes.titlelocation": "left"})
YT = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
METHODS = {"trajectory": "trajectory fit (paper)", "trajectory_nearby": "trajectory + states near consensus",
           "shared_layerwise": "shared, matched layer by layer", "derivative_only": "shared, derivative loss only",
           "chosen": "joint loss, lambda from validation", "projected": "true derivative, projected at every layer",
           "single_anchor": "free coefficients for each anchor"}
FLOOR = 0.02            # smaller ratios are drawn here, so a zero does not stretch the axis
LINES = {"trajectory": ("#257de0", "o"), "projected": ("#f47230", "s"), "derivative_only": ("#00b894", "^"), "chosen": ("#f2a600", "D")}


def load(folder):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "*.json")))]
    if not recs:
        raise SystemExit(f"no result files in {folder}")
    rows = []
    for r in recs:
        for name, v in list(r["results"].items()) + [("chosen", r["results"][r["chosen"]])]:
            e = v.get("errors", {})
            for i, (d, qf, qt) in enumerate(zip(v["delta"], v["q_fit"], v["q_true"])):
                rows.append(dict(model=r["model"], r=r["r_value"], full=r["r"] == "full", seed=r["seed"], method=name, anchor=i,
                                 delta=d, q_fit=qf, q_true=qt, ratio=d / qt, certified=qf + d < 1 or qf - d > 1,
                                 same_side=(qf < 1) == (qt < 1), rollout=e.get("rollout"), one_step=e.get("one_step"),
                                 lam=v.get("lambda"), zero_share=v.get("zero_share")))
    return recs, pd.DataFrame(rows)


def by_seed(df):
    """Medians and shares within a seed first: anchors of one seed share a fit and are not independent."""
    g = df.groupby(["model", "r", "method", "seed"])
    return pd.DataFrame({"ratio": g.ratio.median(), "q_true": g.q_true.median(), "q_fit": g.q_fit.median(),
                         "delta": g.delta.median(), "beats_zero": g.ratio.apply(lambda x: (x < 1).mean()),
                         "certified": g.certified.mean(), "same_side": g.same_side.mean(), "rollout": g.rollout.first(),
                         "zero_share": g.zero_share.first(), "lam": g.lam.first()}).reset_index()


def span(x, f="{:.3f}"):
    x = [v for v in x if v is not None and v == v]
    if not x:
        return "-"
    return f.format(np.mean(x)) + ("" if len(x) == 1 else f" [{f.format(min(x))}, {f.format(max(x))}]")


def pct(x):
    return span([100 * v for v in x], "{:.0f}")


def summary(recs, df, s):
    L = ["# Derivative matching: results", "",
         f"{len(recs)} jobs, {df.seed.nunique()} seed(s). Entries are the mean over seeds, with [min, max] over seeds in brackets.",
         "All numbers are on held-out prompts and held-out anchors whose tokens do not occur among training anchors.", "",
         "**ratio** = median delta / q^P. At 1 the fitted derivative is no closer to the true one than zero is (the situation",
         "reported in the paper). **certified** = share of anchors where Corollary 5 decides (q+delta < 1 or q-delta > 1).", ""]
    for model, m in s.groupby("model", sort=False):
        rs = [r for r in recs if r["model"] == model]
        L += [f"## {model}", "", f"d = {rs[0]['d']}, {rs[0]['L']} layers, n = {rs[0]['k']}. Largest gap to the Hugging Face forward pass: "
              f"{max(r['hf_gap'] for r in rs):.1e}.", ""]
        for r, q in m.groupby("r"):
            rr = [x for x in rs if x["r_value"] == r]
            L += [f"### r = {r}  (PCA keeps {100*np.mean([x['variance'] for x in rr]):.0f}% of variance; median q^P "
                  f"{span(q[q.method == 'trajectory'].q_true)})", "",
                  "| fit | ratio | anchors beating zero, % | certified, % | same side of 1, % | rollout error | zero coefficients, % |", "|---|---|---|---|---|---|---|"]
            for k, label in METHODS.items():
                v = q[q.method == k]
                L.append(f"| {label} | {span(v.ratio)} | {pct(v.beats_zero)} | {pct(v.certified)} | {pct(v.same_side)} | {span(v.rollout)} | {pct(v.zero_share.dropna())} |")
            L += ["", f"Chosen lambda per seed: {', '.join(x['chosen'].split('_')[1] for x in rr)}. Identity-map rollout error: "
                  f"{np.mean([x['identity']['rollout'] for x in rr]):.3f}.", ""]
    L += ["## Verdict", ""]
    for (model, r), q in s.groupby(["model", "r"], sort=False):
        v = lambda k, c="ratio": q[q.method == k][c]
        t, c = v("trajectory"), v("chosen")
        word = "below the zero baseline in every seed" if c.max() < 1 else "NOT reliably below the zero baseline"
        cost = v("chosen", "rollout").mean() / v("trajectory", "rollout").mean() - 1
        L.append(f"- {model}, r = {r}: ratio {t.mean():.2f} -> {c.mean():.2f} ({word}); rollout error {cost:+.0%}; "
                 f"certified {100*v('trajectory', 'certified').mean():.0f}% -> {100*v('chosen', 'certified').mean():.0f}%. "
                 f"Sharing coefficients alone leaves {v('derivative_only').mean():.2f}.")
    L += ["", "## How to read the ladder", "",
          "- `projected` is the true derivative projected to r dimensions after every layer. It is what you get by treating the",
          "  discarded coordinates as absent. It is NOT a floor: coefficients can partly compensate for them.",
          "- `free coefficients for each anchor` tests that. If it is far below `projected`, the r-dimensional form can represent",
          "  the derivative at one anchor, and the obstacle is using ONE set of coefficients for all anchors.",
          "- `derivative loss only` is the best shared fit found for the derivative, ignoring trajectories. If it stays near 1, no",
          "  reweighting of losses will help: the coefficients must depend more on the state than (7) allows.",
          "- The gap between `trajectory` and `derivative loss only` is what the trajectory data alone fails to teach.",
          "- When r is the full centered space, `projected` must be zero up to rounding. That is a check on the code.",
          f"- In `ladder.png`, ratios below {FLOOR} are drawn at {FLOOR}.", ""]
    for r in recs:
        for n, v in r["results"].items():
            q = v.get("loss")
            if q and not q[-1] <= 1.5 * q[0]:                                # pruning may cost a little; also true for NaN
                L.append(f"**WARNING: {r['model']} r = {r['r']} seed {r['seed']}, {n}: training loss went from {q[0]:.3g} to "
                         f"{q[-1]:.3g}. Lower joint.lr or raise joint.steps before using this row.**")
        if r["r"] == "full":
            w = np.max(np.array(r["results"]["projected"]["delta"]) / np.array(r["results"]["projected"]["q_true"]))
            if w > 1e-6:
                L.append(f"**CHECK FAILED: {r['model']} seed {r['seed']}: projected error at full r is {w:.1e}.**")
    return "\n".join(L)


def fig_ladder(s, path):
    models = list(dict.fromkeys(s.model))
    fig, ax = plt.subplots(1, len(models), figsize=(3.3 * len(models) + 0.4, 3.9), sharey=True, squeeze=False)
    for x, m in zip(ax[0], models):
        for k, (c, mk) in LINES.items():
            q = s[(s.model == m) & (s.method == k)].groupby("r").ratio
            y = q.mean().clip(lower=FLOOR)
            x.plot(y.index, y, color=c, marker=mk, ms=6, lw=2, mec="white", label=METHODS[k])
            x.fill_between(y.index, q.min().clip(lower=FLOOR), q.max().clip(lower=FLOOR), color=c, alpha=0.12, lw=0)
        x.axhline(1, color=SOFT, lw=1, ls=(0, (4, 3)))
        rv = sorted(s[s.model == m].r.unique())
        x.set_xscale("log", base=2); x.set_yscale("log"); x.set_xticks(rv, [str(int(v)) for v in rv]); x.minorticks_off()
        x.set_yticks(YT, [f"{v:g}" for v in YT]); x.set_ylim(FLOOR * 0.8, max(2, 1.3 * s[s.method.isin(LINES)].ratio.max()))
        x.set(title=m, xlabel="reduced dimension r")
    ax[0][0].set_ylabel("median $\\delta/q^P$  (dashed: no better than zero)")
    fig.legend(*ax[0][0].get_legend_handles_labels(), loc="lower center", ncols=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)


def fig_tradeoff(s, path):
    models = list(dict.fromkeys(s.model))
    fig, ax = plt.subplots(1, len(models), figsize=(3.3 * len(models) + 0.4, 3.8), squeeze=False)
    for x, m in zip(ax[0], models):
        q = s[(s.model == m) & s.method.str.startswith("joint_")]
        rv = sorted(q.r.unique()); show = [rv[0]] + ([rv[-1]] if len(rv) > 1 else [])
        for r, c, mk in zip(show, ("#257de0", "#f47230"), ("o", "s")):
            y = q[q.r == r].groupby("lam")[["rollout", "ratio"]].mean()
            x.plot(y.rollout, y.ratio, color=c, marker=mk, ms=6, lw=1.5, mec="white", label=f"joint loss, {'smallest' if r == show[0] else 'largest'} r")
            for lam, row in y.iterrows():
                x.annotate(f"{lam:g}", (row.rollout, row.ratio), xytext=(5, 4), textcoords="offset points", fontsize=7, color=SOFT)
            p = s[(s.model == m) & (s.method == "trajectory") & (s.r == r)]
            x.plot(p.rollout.mean(), p.ratio.mean(), marker="*", ms=12, color=c, mec="white", ls="none", label=f"paper's fit, {'smallest' if r == show[0] else 'largest'} r")
        x.axhline(1, color=SOFT, lw=1, ls=(0, (4, 3)))
        x.set(title=m, xlabel="rollout error on test prompts"); x.margins(x=0.15, y=0.12); x.xaxis.set_major_locator(MaxNLocator(4))
    ax[0][0].set_ylabel("median $\\delta/q^P$  (labels: $\\lambda$)")
    fig.legend(*ax[0][0].get_legend_handles_labels(), loc="lower center", ncols=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); ap.add_argument("--out", default="report")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    recs, df = load(a.results)
    s = by_seed(df)
    df.to_csv(os.path.join(a.out, "all_anchors.csv"), index=False)
    s.to_csv(os.path.join(a.out, "by_seed.csv"), index=False)
    text = summary(recs, df, s)
    open(os.path.join(a.out, "summary.md"), "w").write(text)
    fig_ladder(s, os.path.join(a.out, "ladder.png")); fig_tradeoff(s, os.path.join(a.out, "tradeoff.png"))
    print(text)


if __name__ == "__main__":
    main()
