"""Run the grid. Each process takes the next free job, so start one per GPU (run.sh does).

    python -m dermatch.run --config config.yaml --out results
"""
import argparse
import json
import os
import random
import time
import traceback
import torch
import yaml
from . import prompts
from .core import Net, check_against_hf
from .matching import shared_layerwise, single_anchor, train
from .reduced import Reduction, errors, fit, fit_select, zero_share
from .transverse import compose, model_transverse, norms, true_transverse


def load_model(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return AutoModelForCausalLM.from_pretrained(path), AutoTokenizer.from_pretrained(path)


def pick_anchors(ids, want, seed):
    """{split: [(prompt, position)]}. Pairs (token, position) are distinct and no token
    id occurs in two splits, so a test anchor is never a near copy of a training one."""
    rng, taken, out = random.Random(seed), set(), {}
    for part in ("test", "val", "train"):
        seen, cand = set(), [(p, i) for p in range(len(ids[part])) for i in range(ids[part].shape[1])]
        rng.shuffle(cand)
        rows, mine = [], set()
        # val and test may use at most a quarter of their tokens' ids, so training keeps common words too
        limit = None if part == "train" else max(1, len(set(ids[part].flatten().tolist())) // 2)
        for p, i in cand:
            t = int(ids[part][p, i])
            if t in taken or (t, i) in seen or (limit and t not in mine and len(mine) >= limit):
                continue
            seen.add((t, i)); mine.add(t); rows.append((p, i))
            if len(rows) == want[part]:
                break
        taken |= mine
        out[part] = rows
    return out


def run_job(job, cfg, device):
    t0, k = time.time(), cfg["n"]
    torch.manual_seed(job["seed"])
    hf, tok = load_model(job["path"])
    net = Net(hf, device)
    ids = prompts.split(prompts.load(cfg.get("prompts_file"), cfg["per_family"]), cfg["families"], tok, k, job["seed"])
    hf_gap = check_against_hf(net, hf, ids["test"][:4])
    if hf_gap > 1e-4:
        raise RuntimeError(f"our forward pass differs from Hugging Face by {hf_gap:.1e}")
    del hf
    with torch.no_grad():
        X = {s: net.run(net.embed(v)) for s, v in ids.items()}               # [L+1, prompts, n, d]
        r = net.d - 1 if job["r"] == "full" else job["r"]
        red = Reduction(X["train"], r)
        Z = {s: red.down(x) for s, x in X.items()}
        picks = pick_anchors(ids, cfg["anchors"], job["seed"])
        z0 = {s: torch.stack([Z[s][0, p, i] for p, i in v]) for s, v in picks.items()}
        true = {s: true_transverse(net, red, red.up(v)) for s, v in z0.items()}   # C, A, K, trajectory
        base = {s: norms(v[0], k) for s, v in true.items()}

        # states a small way from consensus toward a real prompt, pushed through the true network
        x0, near = X["train"][0], []
        for t in cfg["nearby_scales"]:
            c = x0.mean(1, keepdim=True)
            near.append(red.down(net.run(c + t * (x0 - c))))
        near = torch.cat(near, 1)

    results = {}

    def report(name, C, model=None, which=slice(None), extra=None):
        t, q = true["test"][0][which], base["test"][which]
        rec = {"delta": norms(C - t, k).tolist(), "q_fit": norms(C, k).tolist(), "q_true": q.tolist()}
        if model is not None:
            rec["errors"] = errors(model, Z["test"])
            rec["val_errors"] = errors(model, Z["val"])
            rec["val_ratio"] = (norms(model_transverse(model, z0["val"]) - true["val"][0], k) / base["val"]).median().item()
            rec["zero_share"] = zero_share(model)
            rec["loss"] = model.get("loss")
        results[name] = rec | (extra or {})

    with torch.no_grad():
        own = lambda m: model_transverse(m, z0["test"])
        report("projected", compose(list(true["test"][1].unbind(1)), list(true["test"][2].unbind(1))))
        m = shared_layerwise(*true["train"][1:])
        report("shared_layerwise", own(m), m)
        t, traj = fit_select(Z["train"], Z["val"], cfg["ridge"], cfg["thresholds"])
        report("trajectory", own(traj), traj, extra={"threshold": t})
        t, m2 = fit_select(Z["train"], Z["val"], cfg["ridge"], cfg["thresholds"], near)
        report("trajectory_nearby", own(m2), m2, extra={"threshold": t})
        dense = fit(Z["train"], cfg["ridge"], 0)
    c = min(cfg["single_anchor"]["count"], len(z0["test"]))
    report("single_anchor", single_anchor(true["test"][1][:c], true["test"][2][:c], true["test"][0][:c], k,
                                          cfg["single_anchor"]), which=slice(0, c))
    results["single_anchor"]["projected_same"] = results["projected"]["delta"][:c]
    d = train(m, Z["train"], z0["train"], true["train"][0], k, 1.0, cfg["joint"], job["seed"], trajectory=False)
    with torch.no_grad():
        report("derivative_only", own(d), d)
    for lam in cfg["joint"]["lambdas"]:
        j = train(dense, Z["train"], z0["train"], true["train"][0], k, lam, cfg["joint"], job["seed"])
        with torch.no_grad():
            report(f"joint_{lam}", own(j), j, extra={"lambda": lam})

    # lambda is chosen on validation prompts and anchors only
    allowed = (1 + cfg["joint"]["rollout_slack"]) * results["trajectory"]["val_errors"]["rollout"]
    js = [n for n in results if n.startswith("joint_")]
    ok = [n for n in js if results[n]["val_errors"]["rollout"] <= allowed] or \
         [min(js, key=lambda n: results[n]["val_errors"]["rollout"])]
    chosen = min(ok, key=lambda n: results[n]["val_ratio"])
    return {**job, "r_value": r, "d": net.d, "L": net.L, "k": k, "hf_gap": hf_gap, "variance": red.variance,
            "prompts": {s: len(v) for s, v in ids.items()}, "anchors": {s: len(v) for s, v in picks.items()},
            "identity": errors(None, Z["test"]), "chosen": chosen, "results": results, "seconds": time.time() - t0}


def jobs(cfg):
    return [{"model": m["name"], "path": m["path"], "r": r, "seed": s}
            for s in cfg["seeds"] for m in cfg["models"] for r in m["r"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml"); ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="", help="run only jobs whose key contains this text")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    os.makedirs(a.out, exist_ok=True)
    failed = 0
    for job in jobs(cfg):
        key = f"{job['model']}_r{job['r']}_s{job['seed']}"
        path = os.path.join(a.out, key)
        if a.only not in key or os.path.exists(path + ".json") or os.path.exists(path + ".error"):
            continue
        try:
            os.close(os.open(path + ".claim", os.O_CREAT | os.O_EXCL))       # another process may have this one
        except FileExistsError:
            continue
        try:
            res = run_job(job, cfg, a.device)
            with open(path + ".tmp", "w") as f:
                json.dump(res, f)
            os.replace(path + ".tmp", path + ".json")
        except Exception:                                                    # one bad job must not stop the rest
            with open(path + ".error", "w") as f:
                f.write(traceback.format_exc())
            print(f"{key} FAILED, see {path}.error", flush=True)
            failed += 1
            continue
        finally:
            os.unlink(path + ".claim")
        med = lambda n: torch.tensor(res["results"][n]["delta"]).div(torch.tensor(res["results"][n]["q_true"])).median().item()
        print(f"{key}: median delta/q  trajectory {med('trajectory'):.3g}  chosen {res['chosen']} {med(res['chosen']):.3g}"
              f"  ({res['seconds']:.0f}s)", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
