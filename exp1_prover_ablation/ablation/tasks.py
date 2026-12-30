"""Build the theorem pool, validate it, and choose the final set.

    python -m ablation.tasks build    -> candidates.jsonl
    python -m ablation.tasks gold     -> gold.jsonl      (original proofs through our own checker)
    python -m ablation.tasks select   -> tasks.jsonl     (needs gold.jsonl and plans.jsonl)
"""
import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from .common import append_jsonl, load_config, read_jsonl, w, write_jsonl
from .lean import check
from .leansrc import open_repo, proof_lines

DEFS = ("def", "structure", "abbrev", "class", "inductive")


def definitions(repo, text, file, line, limit, skip=""):
    """Project definitions needed to read `text`, two levels deep, dependencies first."""
    out, todo = [], [(b, 0) for b in repo.mentions(text, file, line, skip) if b.kind in DEFS]
    while todo and len(out) < limit:
        b, depth = todo.pop(0)
        if b in out:
            continue
        out.append(b)
        if depth < 2:
            todo += [(c, depth + 1) for c in repo.mentions(b.text, b.file, b.line, b.full) if c.kind in DEFS]
    out.sort(key=lambda b: (len(repo.upstream(b.file)), b.file, b.line))
    return [{"name": b.full, "file": b.file, "text": repo.signature(b)} for b in out]


def make_task(repo, b, cfg):
    defs = definitions(repo, b.stmt, b.file, b.line, cfg["max_definitions"], b.full)
    known = {d["name"] for d in defs}
    ptr = [p for p in repo.mentions(b.proof, b.file, b.line, b.full) if p.full not in known and len(p.name) > 2]
    return {"id": b.full, "file": b.file, "line": b.line, "name": b.name, "stmt": b.stmt, "in_prefix": b.in_prefix,
            "scope": b.scope, "gold": b.proof, "gold_lines": proof_lines(b.proof), "definitions": defs,
            "pointers": [{"name": p.full, "file": p.file, "text": repo.signature(p)} for p in ptr]}


def build(cfg, repo):
    t = cfg["tasks"]
    only = {l.strip() for l in open(t["names_file"])} if t.get("names_file") else None
    pool, seen = {tuple(b): [] for b in t["bins"]}, set()
    for bs in repo.files.values():
        for b in bs:
            if not b.stmt or b.full in seen or (only is not None and b.full not in only):
                continue
            seen.add(b.full)
            if not b.proof.lstrip().startswith("by") or "termination_by" in b.proof:
                continue
            for lo, hi in pool:
                if lo <= proof_lines(b.proof) <= hi:
                    pool[lo, hi].append(b)
    rng, chosen = random.Random(cfg["seed"]), []
    each = -(-t["candidates"] // len(pool))
    for (lo, hi), bs in pool.items():
        rng.shuffle(bs)
        kept = []
        for b in bs:
            if len(kept) == each:
                break
            task = make_task(repo, b, t)
            if task["pointers"]:                    # otherwise the pointer condition changes nothing
                kept.append(task | {"bin": f"{lo}-{hi}"})
        print(f"proofs of {lo}-{hi} lines: {len(bs)} available, {len(kept)} kept")
        chosen += kept
    write_jsonl(w(cfg, "candidates.jsonl"), chosen)
    print(f"{len(chosen)} candidates")


def gold(cfg, repo):
    path = w(cfg, "gold.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    todo = [t for t in read_jsonl(w(cfg, "candidates.jsonl")) if t["id"] not in done]

    def one(t):
        ok, reason, msg = check(repo, t["file"], t["line"], t["in_prefix"], t["name"], t["stmt"], [t["gold"]],
                                cfg["lean"]["timeout"])[0]
        return {"id": t["id"], "ok": ok, "reason": reason, "message": msg}

    with ThreadPoolExecutor(cfg["lean"]["workers"]) as ex:
        for r in ex.map(one, todo):
            append_jsonl(path, r)
    rows = read_jsonl(path)
    good = sum(r["ok"] for r in rows)
    print(f"original proofs accepted by the checker: {good}/{len(rows)}")
    if rows and good < 0.8 * len(rows):
        print("WARNING: under 80%. Look at `message` in gold.jsonl before spending GPU time; "
              "the library may not be built, or the checkout may differ from `commit`.")


def select(cfg):
    ok = {r["id"] for r in read_jsonl(w(cfg, "gold.jsonl")) if r["ok"]}
    plans = {r["id"]: r["plan"] for r in read_jsonl(w(cfg, "plans.jsonl")) if r["plan"]}
    bins = {}
    for t in read_jsonl(w(cfg, "candidates.jsonl")):
        if t["id"] in ok and t["id"] in plans:
            bins.setdefault(t["bin"], []).append(t | {"plan": plans[t["id"]]})
    out, left, want = [], sorted(bins.values(), key=len), cfg["tasks"]["final"]
    for i, ts in enumerate(left):                   # small bins first, so larger ones fill the gap
        out += ts[:(want - len(out)) // (len(left) - i)]
    write_jsonl(w(cfg, "tasks.jsonl"), out)
    print(f"{len(out)} theorems selected:", {b: sum(t["bin"] == b for t in out) for b in bins})
    if len(out) < want:
        print(f"WARNING: wanted {want}. Raise tasks.candidates to get more.")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["build", "gold", "select"])
    ap.add_argument("--config", default="config.yaml"); a = ap.parse_args()
    cfg = load_config(a.config)
    if a.step == "select":
        return select(cfg)
    {"build": build, "gold": gold}[a.step](cfg, open_repo(cfg))


if __name__ == "__main__":
    main()
