"""Tables, figures and a verdict from the JSON files written by run.py.

    python -m critrad.analyze --results results --out report
"""
import argparse
import glob
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLOR = {"linear": "#257de0", "mlp": "#f47230", "transformer": "#00b894"}
MARK = {"linear": "o", "mlp": "s", "transformer": "^"}
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": SOFT, "axes.edgecolor": AXIS, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "axes.titlesize": 10, "axes.titlelocation": "left"})
SMALL_GAIN = 0.05


def load(folder):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "*.json")))]
    if not recs:
        raise SystemExit(f"no result files in {folder}")
    rows = []
    for r in recs:
        for sg, v in r["sigmas"].items():
            rows.append({"key": r["key"], "model": r["model"], "width": r["width"], "n": r["n"], "teacher": r["teacher"],
                         "params": r["params"], "sigma": float(sg), "delta2": v["delta"] ** 2,
                         "delta2_lo": v["delta_ci"][0] ** 2, "delta2_hi": v["delta_ci"][1] ** 2,
                         "error": v["error_mean"], "ratio": v["error_mean"] / v["delta"] ** 2,
                         "late_gain": v["late_gain"], "in_grid": v["in_grid"], "beats_truth": v["beats_truth"],
                         "exact_delta2": r["exact"]["delta"][sg] ** 2 if "exact" in r else np.nan,
                         "exact_error": r["exact"]["error"][sg] if "exact" in r else np.nan})
    df = pd.DataFrame(rows)
    df["ok"] = (df.late_gain < SMALL_GAIN) & df.in_grid & (df.beats_truth >= 0.9)
    return recs, df


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_slopes(d):
    """log ratio = a + b_n log2(n) + b_w log2(width) + b_s log2(sigma)."""
    cols, names = [np.ones(len(d))], []
    for c in ("n", "width", "sigma"):
        if d[c].nunique() > 1:
            cols.append(np.log2(d[c])); names.append(c)
    b = ols(np.stack(cols, 1), np.log2(d.ratio.to_numpy()))
    return dict(zip(names, b[1:]))


def boot_slopes(d, B=1000, seed=0):
    """Bootstrap whole (model, width, n, teacher) cells: rows of one cell share data."""
    rng, groups = np.random.default_rng(seed), [g for _, g in d.groupby("key")]
    point, draws = fit_slopes(d), []
    for _ in range(B):
        s = pd.concat([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        f = fit_slopes(s)
        if set(f) == set(point):
            draws.append(f)
    return {k: (v, *np.percentile([f[k] for f in draws], [2.5, 97.5])) for k, v in point.items()} if draws else {}


def fig_error(df, path):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for m, d in df.groupby("model"):
        for ok, dd in d.groupby("ok"):
            ax.scatter(dd.delta2, dd.error, s=38, marker=MARK[m], facecolor=COLOR[m] if ok else "white",
                       edgecolor="white" if ok else COLOR[m], linewidth=0.8 if ok else 1.2,
                       label=m if ok else f"{m} (failed a check)", zorder=3)
    lim = np.array([df.delta2.min() * 0.6, df.delta2.max() * 1.6])
    ax.plot(lim, lim / 4, color=SOFT, lw=1.2, zorder=2)
    ax.annotate("error = $\\hat\\delta^2/4$", (lim[1], lim[1] / 4), xytext=(-6, 6), textcoords="offset points",
                ha="right", color=SOFT)
    ax.set(xscale="log", yscale="log", xlabel="estimated critical radius squared, $\\hat\\delta^2$",
           ylabel="measured prediction error", title="Does the critical radius track the error?")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_ratio(df, path):
    models = [m for m in ("linear", "mlp", "transformer") if m in set(df.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.3), sharey=True, squeeze=False)
    shades = ["#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]          # one hue, light to dark = narrow to wide
    for ax, m in zip(axes[0], models):
        d = df[df.model == m]
        for c, (w, dd) in zip(shades[1:2] if d.width.nunique() == 1 else shades, d.groupby("width")):
            g = dd.groupby("n").ratio
            ax.plot(g.mean().index, g.mean(), color=c, lw=2, marker="o", ms=5, label=f"width {w}")
            ax.fill_between(g.min().index, g.min(), g.max(), color=c, alpha=0.15, lw=0)
        ax.axhline(0.25, color=SOFT, lw=1, ls=(0, (4, 3)))
        ax.set_xscale("log", base=2); ax.set(title=m, xlabel="sample size n")
        if d.width.nunique() > 1:
            ax.legend(fontsize=8)
    axes[0][0].set_ylabel("error / $\\hat\\delta^2$  (dashed: 1/4)")
    axes[0][0].set_ylim(0, max(0.4, df.ratio.max() * 1.15))
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_curves(recs, path):
    models = [m for m in ("linear", "mlp", "transformer") if any(r["model"] == m for r in recs)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.3), sharey=True, squeeze=False)
    picks = {m: max((r for r in recs if r["model"] == m and r["teacher"] == 0), key=lambda r: (r["n"], r["width"]))
             for m in models}
    top = 1.15 * max(max(np.array(r["curve"]["star"]) / np.array(r["curve"]["delta"])) for r in picks.values())
    for ax, (m, r) in zip(axes[0], picks.items()):
        d = np.array(r["curve"]["delta"])
        ax.plot(d, np.array(r["curve"]["star"]) / d, color=COLOR[m], lw=2, zorder=3)
        fine = np.geomspace(d[0], d[-1], 300)
        for sg, v in r["sigmas"].items():
            ax.plot(fine, fine / (2 * float(sg)), color=SOFT, lw=1)
            ax.plot(v["delta"], v["delta"] / (2 * float(sg)), "o", color=INK, ms=5, zorder=4)
            ax.annotate(f"$\\sigma$={sg}", (2 * float(sg) * top * 0.97, top * 0.97), xytext=(-3, 0),
                        textcoords="offset points", ha="right", va="top", color=SOFT, fontsize=8)
        ax.set_xscale("log")
        ax.set(xlabel="radius $\\delta$  (dot: critical radius)",
               title=f"{m}, n={r['n']}" + (f", width {r['width']}" if r["width"] else ""))
    axes[0][0].set_ylim(0, top); axes[0][0].set_ylabel("$\\mathcal{G}_n(\\delta)/\\delta$")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="report")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs, df = load(a.results)
    df.to_csv(os.path.join(a.out, "all_settings.csv"), index=False)
    L = ["# Critical radius vs. measured error", ""]

    lin = df[df.model == "linear"]
    if len(lin):
        worst = (lin.delta2 / lin.exact_delta2 - 1).abs().max()
        worst_e = (lin.error / lin.exact_error - 1).abs().max()
        L += ["## 1. Control: linear class with a known answer", "",
              f"- Largest gap between estimated and exact radius squared: {worst:.2%}",
              f"- Largest gap between fitted and exact error: {worst_e:.2%}",
              "- " + ("Control passed." if max(worst, worst_e) < 0.05 else
                      "**Control FAILED (gap above 5%). Do not interpret the network results; raise steps or lower lr.**"), ""]
    bad = df[~df.ok]
    L += ["## 2. Quality checks", "",
          f"- {len(df) - len(bad)} of {len(df)} rows pass all checks.",
          f"- Radius still growing in the last quarter of ascent (gain above {SMALL_GAIN:.0%}): {(df.late_gain >= SMALL_GAIN).sum()}",
          f"- Radius outside the ascent grid: {(~df.in_grid).sum()}",
          f"- Fits often worse than f* on training loss, so the theory says nothing: {(df.beats_truth < 0.9).sum()}", ""]

    L += ["## 3. Does error track the squared radius?", "",
          "| class | rows used | mean error / radius^2 | min | max |", "|---|---|---|---|---|"]
    good = df[df.ok]
    for m, d in good.groupby("model"):
        L.append(f"| {m} | {len(d)} | {d.ratio.mean():.3f} | {d.ratio.min():.3f} | {d.ratio.max():.3f} |")
    L += ["", "Drift: change in log2(error / radius^2) per doubling. Zero means the radius captures the effect fully.",
          "Intervals resample whole settings.", "", "| class | per doubling of | drift | 95% interval |", "|---|---|---|---|"]
    for m, d in good.groupby("model"):
        if d.key.nunique() >= 6:
            for k, (v, lo, hi) in boot_slopes(d).items():
                L.append(f"| {m} | {k} | {v:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        else:
            L.append(f"| {m} | - | too few settings | |")
    L += ["", "## How to read this", "",
          "- For a subspace (linear class) error / radius^2 is 1/4 up to a small finite-rank correction.",
          "- The master bound guarantees error below 16 radius^2 with high probability, i.e. a ratio below 16.",
          "- The radius is a lower-bound ESTIMATE: ascent can miss the supremum. A ratio that rises with width may",
          "  therefore be under-optimised ascent; check late_gain and rerun with more steps before blaming the theory.",
          "- When parameters far exceed n the class fits any noise, the radius saturates at 2 sigma and the error at",
          "  sigma^2, so the ratio is 1/4 for a trivial reason. The informative rows have n well above that regime.", ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L))
    fig_error(df, os.path.join(a.out, "error_vs_radius.png"))
    fig_ratio(df, os.path.join(a.out, "ratio_vs_n.png"))
    fig_curves(recs, os.path.join(a.out, "complexity_curves.png"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
