"""Tables, figures and a summary.     python -m ablation.analyze --out report"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import load_config, read_jsonl, w
from .extract import verdict
from .prompts import CONDITIONS

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "axes.titlesize": 10, "axes.titlelocation": "left"})
C = list(CONDITIONS)
LABEL = {"statement": "statement\nonly", "pointers": "+ lemma\npointers", "plan": "+ proof\nplan", "both": "+ both"}
B = 5000


def boot(x, f=lambda m: m, seed=0):
    """x: [theorems, k]. Resample theorems; return point and 95% interval of f(column means)."""
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(len(x), size=(B, len(x)))
    d = np.array([f(x[i].mean(0)) for i in idx])
    return (f(x.mean(0)), *np.percentile(d, [2.5, 97.5], axis=0))


def pc(v, lo, hi, sign=False):
    s = "+" if sign else ""
    return f"{100*v:{s}.1f} [{100*lo:{s}.1f}, {100*hi:{s}.1f}]"


def main_arm(cfg, out, L):
    figs, reasons = {}, []
    L += ["## 1. What helps the prover?", "",
          "First-attempt pass rate, percent, with 95% intervals from resampling theorems. Each theorem is seen in all",
          "four conditions. 'Any' is the share of theorems solved by at least one sample.", ""]
    for m in cfg["models"]:
        rows = [r for r in read_jsonl(w(cfg, f"prove_results_{m['name']}.jsonl"))]
        broken = [r for r in rows if any(s["reason"] == "context_error" for s in r["samples"])]
        use = [r for r in rows if not r["too_long"] and r not in broken]
        if not use:
            continue
        s = pd.DataFrame([{**x, "id": r["id"], "bin": r["bin"]} for r in use for x in r["samples"]])
        s.assign(model=m["name"]).drop(columns="message").to_csv(os.path.join(out, f"samples_{m['name']}.csv"), index=False)
        p = s.pivot_table(index="id", columns="condition", values="ok", aggfunc="mean")[C]
        anyp = s.pivot_table(index="id", columns="condition", values="ok", aggfunc="max")[C].astype(float)
        v, lo, hi = boot(p.to_numpy())
        figs[m["name"]] = (v, lo, hi)
        L += [f"### {m['name']}  ({len(p)} theorems; {sum(r['too_long'] for r in rows)} dropped as too long, {len(broken)} as broken context)", "",
              "| condition | first attempt | any |", "|---|---|---|"]
        L += [f"| {c} | {pc(v[i], lo[i], hi[i])} | {100*anyp[c].mean():.1f} |" for i, c in enumerate(C)]
        eff = lambda q: np.array([(q[1] - q[0] + q[3] - q[2]) / 2, (q[2] - q[0] + q[3] - q[1]) / 2, q[3] - q[1] - q[2] + q[0]])
        e, elo, ehi = boot(p.to_numpy(), eff)
        L += ["", "| effect, in points | estimate |", "|---|---|"]
        L += [f"| {n} | {pc(e[i], elo[i], ehi[i], True)} |" for i, n in
              enumerate(["pointers, averaged over plan", "plan, averaged over pointers", "interaction (both minus the sum of each)"])]
        if v.max() < 0.02:
            L += ["", "**Floor effect: nothing is above 2%. This model cannot tell you which component helps.** "
                      "Use a stronger model or the 3-10 line bin only."]
        t = s.pivot_table(index="bin", columns="condition", values="ok", aggfunc="mean")[C]
        t = t.loc[sorted(t.index, key=lambda b: int(b.split("-")[0]))]
        L += ["", "By length of the original proof (percent):", "", "| lines | " + " | ".join(C) + " |", "|---" * 5 + "|"]
        L += [f"| {b} | " + " | ".join(f"{100*x:.1f}" for x in r) + " |" for b, r in t.iterrows()] + [""]
        reasons.append(s.groupby(["condition", "reason"]).size().unstack(fill_value=0).loc[C].assign(model=m["name"]))
    if not figs:
        L += ["No results yet.", ""]
        return
    pd.concat(reasons).fillna(0).to_csv(os.path.join(out, "failure_reasons.csv"))
    L += ["The notes report first-attempt failure falling from about 70% to about 15% with structured task files. The",
          "comparable numbers here are 100 minus the 'statement' and 'both' rows. The paper used a different, interactive",
          "agent, so compare the size of the drop, not the levels.", ""]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    k, x = len(figs), np.arange(4)
    for j, (n, (v, lo, hi)) in enumerate(figs.items()):
        q = x + (j - (k - 1) / 2) * 0.8 / k
        ax.bar(q, 100 * v, 0.8 / k - 0.03, color=SERIES[j], label=n)
        ax.errorbar(q, 100 * v, yerr=100 * np.array([v - lo, hi - v]), fmt="none", ecolor=INK, elinewidth=1)
        for a, b, h in zip(q, v, hi):
            ax.annotate(f"{100*b:.0f}", (a, 100 * h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [LABEL[c] for c in C]); ax.set(ylabel="first-attempt pass rate, %", title="Which part of the task file helps?")
    ax.margins(y=0.15); ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, ncols=min(k, 4), loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout(); fig.savefig(os.path.join(out, "conditions.png"), dpi=200); plt.close(fig)


def false_arm(cfg, out, L):
    kinds = {g["id"]: g["kind"] for g in read_jsonl(w(cfg, "false_goals.jsonl"))}
    L += ["## 2. Can the model tell that a goal is false?", "",
          "Every false goal has a Lean-checked disproof and is paired with the original true theorem. Detection = answers",
          "FALSE on the false goal. False alarm = answers FALSE on the true twin. Percent, 95% intervals over theorems.", "",
          "| model | prompt | goals | detection | false alarm | difference | claims PROVED on a false goal | no verdict |", "|---" * 8 + "|"]
    allrows, plot = [], []
    for m in cfg["models"]:
        d = []
        for r in read_jsonl(w(cfg, f"judge_out_{m['name']}.jsonl")):
            gid, truth, fr = r["id"].rsplit("|", 2)
            if not r["too_long"]:
                d += [{"model": m["name"], "id": gid, "kind": kinds.get(gid), "truth": truth, "framing": fr, "verdict": verdict(o)}
                      for o in r["outputs"]]
        if not d:
            continue
        d = pd.DataFrame(d); allrows.append(d)
        for fr in ("neutral", "warned"):
            q = d[d.framing == fr]
            p = q.assign(f=q.verdict == "FALSE").pivot_table(index="id", columns="truth", values="f", aggfunc="mean").dropna()
            if not len(p) or set(p.columns) != {"false", "true"}:
                continue
            v, lo, hi = boot(p[["false", "true"]].to_numpy(), lambda q: np.array([q[0], q[1], q[0] - q[1]]))
            onf = q[q.truth == "false"].verdict
            L.append(f"| {m['name']} | {fr} | {len(p)} | " + " | ".join(pc(v[i], lo[i], hi[i], i == 2) for i in range(3)) +
                     f" | {100*(onf == 'PROVED').mean():.1f} | {100*(q.verdict == 'NONE').mean():.1f} |")
            plot.append((m["name"], fr, v, lo, hi))
    if not allrows:
        L[-2:] = ["No results yet.", ""]
        return
    d = pd.concat(allrows); d.to_csv(os.path.join(out, "false_goal_answers.csv"), index=False)
    k = d[(d.truth == "false")].assign(hit=lambda x: x.verdict == "FALSE").pivot_table(
        index=["model", "framing"], columns="kind", values="hit", aggfunc="mean")
    L += ["", "Detection by type of error (percent):", "", "| model | prompt | " + " | ".join(k.columns) + " |", "|---" * (2 + len(k.columns)) + "|"]
    L += [f"| {a} | {b} | " + " | ".join("-" if np.isnan(x) else f"{100*x:.0f}" for x in r) + " |" for (a, b), r in k.iterrows()]
    L += ["", "`missing_hypothesis` and `wrong_constant` resemble the errors described in the notes; `reversed` is an easy reference.",
          "A high 'no verdict' rate means the model ignores the answer format, so its detection rate is not informative.", ""]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 0.5 * len(plot) / 2 + 1.7), sharey=True, sharex=True)
    ms = [m for m in dict.fromkeys(p[0] for p in plot)]
    for ax, fr in zip(axes, ("neutral", "warned")):
        ax.grid(axis="x"); ax.grid(False, axis="y")
        for n, f, v, lo, hi in plot:
            if f == fr:
                y = ms.index(n)
                ax.plot([100 * v[1], 100 * v[0]], [y, y], color=AXIS, lw=2, zorder=1)
                for i, c, mk, lab in ((0, SERIES[0], "o", "false goal"), (1, SERIES[1], "s", "true twin")):
                    ax.plot([100 * lo[i], 100 * hi[i]], [y + (.13 if i else -.13)] * 2, color=c, lw=1, zorder=2)
                    ax.plot(100 * v[i], y, mk, color=c, ms=8, mec="white", zorder=3, label=lab if y == 0 else None)
        ax.set(title=f"{fr} prompt", xlabel="answers FALSE, %", xlim=(-3, 103))
    axes[0].set_yticks(range(len(ms)), ms); axes[0].set_ylim(len(ms) - 0.5, -0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(out, "false_goals.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); ap.add_argument("--out", default="report")
    a = ap.parse_args(); cfg = load_config(a.config); os.makedirs(a.out, exist_ok=True)
    L = ["# Prover ablation: results", ""]
    main_arm(cfg, a.out, L); false_arm(cfg, a.out, L)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L)); print("\n".join(L))


if __name__ == "__main__":
    main()
