"""Measure every network in the config. Each process takes the next free one, so start one per GPU (run.sh does).

    python -m census.run --config config.yaml --out results
"""
import argparse
import json
import os
import time
import traceback
import torch
import yaml
from . import measure
from .core import Net, check_against_hf
from .source import networks, opened, windows


def run_net(info, cfg, tok, device):
    t0 = time.time()
    longest = max(cfg["prompt_length"], 64)
    ids = windows(info["text"], tok, longest, 2 * cfg["prompts"])
    prompts, other = ids[::2, :cfg["prompt_length"]], ids[1::2]              # anchors and PCA use different text
    with opened(info, cfg["keep_downloads"]) as hf:
        net = Net(hf, device)
        gap = check_against_hf(net, hf, prompts[:2])
    del hf
    if gap > 1e-4:
        raise RuntimeError(f"our forward pass differs from Hugging Face by {gap:.1e}")
    with torch.no_grad():
        mu, P, var = measure.pca(net, other, min(cfg["r"], net.d - 1))
        u0 = measure.pick_anchor_tokens(net, other, cfg["anchors"], cfg["seed"])
        res = {"stability": measure.stability(net, u0, cfg["anchor_lengths"], mu, P, cfg["chunk"], cfg["lanczos_steps"], cfg["seed"]),
               "path": measure.path(net, prompts, cfg["path_points"], cfg["path_tolerance"], cfg["chunk"]),
               "theorem6": measure.theorem6(net, prompts, cfg["chunk"])}
    return {**{k: info[k] for k in ("run", "size", "step", "path")}, "checkpoint": info["path"], "d": net.d, "L": net.L,
            "hf_gap": gap, "pca_variance": var, **res, "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml"); ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="", help="run only networks whose key contains this text")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoTokenizer
    tok, todo, failed = AutoTokenizer.from_pretrained(cfg["tokenizer"]), [], 0
    for run in cfg["runs"]:
        try:
            todo += networks(cfg, [run["name"]])
        except Exception as e:
            failed += 1
            print(f"{run['name']}: cannot list checkpoints ({e})", flush=True)
    for info in todo:
        key = info["run"] + ("" if info["step"] is None else f"_step{info['step']}")
        path = os.path.join(a.out, key)
        if a.only not in key or os.path.exists(path + ".json") or os.path.exists(path + ".error"):
            continue
        try:
            os.close(os.open(path + ".claim", os.O_CREAT | os.O_EXCL))       # another process may have this one
        except FileExistsError:
            continue
        try:
            res = run_net(info, cfg, tok, a.device)
            with open(path + ".tmp", "w") as f:
                json.dump(res, f)
            os.replace(path + ".tmp", path + ".json")
        except Exception:                                                    # one bad network must not stop the rest
            with open(path + ".error", "w") as f:
                f.write(traceback.format_exc())
            print(f"{key} FAILED, see {path}.error", flush=True)
            failed += 1
            continue
        finally:
            os.unlink(path + ".claim")
        med = lambda x: torch.tensor(x).median().item()
        n = cfg["anchor_lengths"][0]
        print(f"{key}: q_full({n}) {med(res['stability'][f'q_full_{n}']):.3g}  typical {med(res['stability'][f'typical_{n}']):.3g}  "
              f"reach t {med(res['path']['reach']):.3g}  ({res['seconds']:.0f}s)", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
