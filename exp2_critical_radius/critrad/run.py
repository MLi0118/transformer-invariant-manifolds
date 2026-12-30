"""Run the grid in a config file. Finished settings are skipped, so an
interrupted run continues where it stopped.

    python -m critrad.run --config config.yaml --out results
    python -m critrad.run ... --shard 0/4      # one process per GPU
"""
import argparse
import itertools
import json
import math
import os
import time
import torch
import yaml
from .models import MODELS, make_teacher, n_params
from .radius import estimate_pool
from .erm import fit_all


def settings(cfg):
    for c in cfg["classes"]:
        for width, n, t in itertools.product(c.get("widths", [0]), cfg["n"], range(cfg["teachers"])):
            yield {"model": c["model"], "width": width, "n": n, "teacher": t,
                   "d_in": c.get("d_in", cfg["d_in"]),
                   "extra": {k: v for k, v in c.items() if k not in ("model", "widths", "d_in")}}


def key(s):
    return f"{s['model']}_d{s['d_in']}_w{s['width']}_n{s['n']}_t{s['teacher']}"


def run_one(s, cfg, device):
    t0 = time.time()
    seed = cfg["seed"] + 1000 * s["teacher"]
    # x and noise depend only on (seed, n, d_in): classes face the same data
    data = torch.Generator().manual_seed(seed * 7919 + s["n"] * 31 + s["d_in"])
    x = torch.randn(s["n"], s["d_in"], generator=data).to(device)
    noise = torch.randn(cfg["draws"], s["n"], generator=data).to(device)
    fresh = torch.randn(cfg["fit_draws"], s["n"], generator=data).to(device)   # for the fits
    gen = torch.Generator(device=device).manual_seed(seed + s["width"])
    model = MODELS[s["model"]](d_in=s["d_in"], width=s["width"], **s["extra"])
    teacher, fstar = make_teacher(model, x, gen)

    a, e = cfg["ascent"], cfg["erm"]
    pool, early, _ = estimate_pool(model, x, teacher, fstar, noise, cfg["delta_grid"], a["restarts"],
                                   a["steps"], a["lr"], gen, cfg["max_parallel"])
    fits = fit_all(model, x, teacher, fstar, fresh, cfg["sigmas"], e["restarts"], e["steps"], e["lr"],
                   gen, cfg["max_parallel"])

    # stay inside the ascent grid: beyond it the pool holds no large candidates
    curve_d = torch.logspace(math.log10(min(cfg["delta_grid"])), math.log10(max(cfg["delta_grid"])), 40).tolist()
    res = {**s, "key": key(s), "params": n_params(model), "sigmas": {}, "fits": fits,
           "curve": {"delta": curve_d,
                     "star": [float(pool.star(d).mean()) for d in curve_d],
                     "star_one_sided": [float(pool.star(d, False).mean()) for d in curve_d]}}
    boot = torch.Generator().manual_seed(0)
    lo, hi = min(cfg["delta_grid"]), max(cfg["delta_grid"])
    for sg in cfg["sigmas"]:
        r = pool.critical_radius(sg)
        r_early = early.critical_radius(sg)
        bs = sorted(pool.critical_radius(sg, idx=torch.randint(cfg["draws"], (cfg["draws"],), generator=boot))
                    for _ in range(cfg["bootstrap"]))
        errs = [f["error"] for f in fits if f["sigma"] == sg]
        res["sigmas"][str(sg)] = {
            "delta": r, "delta_one_sided": pool.critical_radius(sg, two_sided=False),
            "delta_ci": [bs[int(.025 * len(bs))], bs[min(len(bs) - 1, int(.975 * len(bs)))]] if bs else None,
            # growth of delta^2 over the last quarter of ascent; large = not converged
            "late_gain": (r / r_early) ** 2 - 1,
            "in_grid": lo <= r <= hi,
            "error_mean": sum(errs) / len(errs),
            "beats_truth": sum(f["beats_truth"] for f in fits if f["sigma"] == sg) / len(errs)}
    if s["model"] == "linear":
        Q, _ = torch.linalg.qr(x.double())
        proj = (noise.double() @ Q).norm(dim=1).mean().item() / s["n"] ** 0.5
        fproj = ((fresh.double() @ Q).pow(2).sum(1).mean() / s["n"]).item()
        res["exact"] = {"G_over_delta": proj,
                        "delta": {str(g): 2 * g * proj for g in cfg["sigmas"]},
                        "error": {str(g): g * g * fproj for g in cfg["sigmas"]}}
    res["seconds"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shard", default="0/1", help="i/N: run every N-th setting, starting at i")
    ap.add_argument("--only", default="", help="run only settings whose key contains this text")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    torch.set_float32_matmul_precision("high")
    i, N = map(int, args.shard.split("/"))
    todo = [s for s in settings(cfg) if args.only in key(s)][i::N]
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(todo)} settings on {args.device}", flush=True)
    for j, s in enumerate(todo):
        path = os.path.join(args.out, key(s) + ".json")
        if os.path.exists(path):
            continue
        res = run_one(s, cfg, args.device)
        with open(path + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(path + ".tmp", path)
        msg = "  ".join(f"sigma={g}: delta^2={v['delta']**2:.4g} error={v['error_mean']:.4g}"
                        for g, v in res["sigmas"].items())
        print(f"[{j+1}/{len(todo)}] {key(s)}  {msg}  ({res['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
