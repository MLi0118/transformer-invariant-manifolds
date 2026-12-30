"""Main arm: which part of the task file helps?

    python -m ablation.prover plan-prompts           -> plan_prompts.jsonl
    python -m ablation.prover plans                  -> plans.jsonl (after generating plan_out.jsonl)
    python -m ablation.prover prompts                -> prove_prompts.jsonl
    python -m ablation.prover check --model NAME     -> prove_results_NAME.jsonl
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from .common import append_jsonl, load_config, read_jsonl, w, write_jsonl
from .extract import answer_text, proof_from
from .lean import check
from .leansrc import open_repo
from . import prompts


def plan_prompts(cfg):
    ok = {r["id"] for r in read_jsonl(w(cfg, "gold.jsonl")) if r["ok"]}
    write_jsonl(w(cfg, "plan_prompts.jsonl"), [{"id": t["id"], "prompt": prompts.write_plan(t)}
                                               for t in read_jsonl(w(cfg, "candidates.jsonl")) if t["id"] in ok])


def plans(cfg):
    tasks, rows = {t["id"]: t for t in read_jsonl(w(cfg, "candidates.jsonl"))}, []
    for r in read_jsonl(w(cfg, "plan_out.jsonl")):
        best, leaks = None, []
        for o, fin in zip(r["outputs"], r["finish"]):
            text = answer_text(o).strip()
            leaks = prompts.plan_leaks(text, tasks[r["id"]])
            if text and not leaks and fin == "stop":
                best = text
                break
        rows.append({"id": r["id"], "plan": best, "leaks": [] if best else leaks})
    write_jsonl(w(cfg, "plans.jsonl"), rows)
    print(f"plans without Lean names: {sum(bool(r['plan']) for r in rows)}/{len(rows)}")


def prove_prompts(cfg):
    write_jsonl(w(cfg, "prove_prompts.jsonl"), [{"id": f"{t['id']}|{c}", "prompt": prompts.prove(t, c)}
                                                for t in read_jsonl(w(cfg, "tasks.jsonl")) for c in prompts.CONDITIONS])


def check_all(cfg, model):
    repo, tasks = open_repo(cfg), {t["id"]: t for t in read_jsonl(w(cfg, "tasks.jsonl"))}
    path = w(cfg, f"prove_results_{model}.jsonl")
    done, byt = {r["id"] for r in read_jsonl(path)}, {}
    for r in read_jsonl(w(cfg, f"prove_out_{model}.jsonl")):
        tid, cond = r["id"].rsplit("|", 1)
        byt.setdefault(tid, {})[cond] = r
    todo = [t for t in byt if t not in done and t in tasks and len(byt[t]) == len(prompts.CONDITIONS)]

    def one(tid):
        t, rows, flat = tasks[tid], byt[tid], []
        for c, r in rows.items():
            for k, (o, fin) in enumerate(zip(r["outputs"], r["finish"])):
                flat.append((c, k, fin, proof_from(o, t["name"])))
        res = check(repo, t["file"], t["line"], t["in_prefix"], t["name"], t["stmt"], [f[3] for f in flat],
                    cfg["lean"]["timeout"])
        return {"id": tid, "bin": t["bin"], "too_long": any(r["too_long"] for r in rows.values()),
                "samples": [{"condition": c, "sample": k, "ok": ok, "message": msg,
                             "reason": "cut_off" if reason == "no_answer" and fin == "length" else reason}
                            for (c, k, fin, _), (ok, reason, msg) in zip(flat, res)]}

    print(f"{model}: checking {len(todo)} theorems", flush=True)
    with ThreadPoolExecutor(cfg["lean"]["workers"]) as ex:
        for i, r in enumerate(ex.map(one, todo), 1):
            append_jsonl(path, r)
            if i % 10 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["plan-prompts", "plans", "prompts", "check"])
    ap.add_argument("--config", default="config.yaml"); ap.add_argument("--model")
    a = ap.parse_args(); cfg = load_config(a.config)
    if a.step == "check":
        return check_all(cfg, a.model)
    {"plan-prompts": plan_prompts, "plans": plans, "prompts": prove_prompts}[a.step](cfg)


if __name__ == "__main__":
    main()
