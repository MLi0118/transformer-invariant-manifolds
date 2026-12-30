"""False-goal arm: can a model tell that its goal is false?

    python -m ablation.falsegoals mutate      -> mutants.jsonl      (well-typed, truth unknown)
    python -m ablation.falsegoals certify     -> false_goals.jsonl  (after generating disproof_out.jsonl)
    python -m ablation.falsegoals prompts     -> judge_prompts.jsonl

A changed statement can still be true. We only use one if Lean accepts a proof
of its negation, written by the helper model or by you: put your proof (the
text after `:=`) in manual_disproofs/<id>.lean.
"""
import argparse
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from .common import load_config, read_jsonl, w, write_jsonl
from .extract import proof_from
from .lean import _batch, check
from .leansrc import CLOSE, IDENT, OPEN, mask, open_repo
from .tasks import definitions
from . import prompts


def depth0(m):
    d = 0
    for i, c in enumerate(m):
        if c in OPEN:
            d += 1
        elif c in CLOSE:
            d -= 1
        elif d == 0:
            yield i, c


def groups(s):
    """Top-level bracket groups of a binder list."""
    m, out, d, a = mask(s), [], 0, 0
    for i, c in enumerate(m):
        if c in OPEN:
            a = i if d == 0 else a
            d += 1
        elif c in CLOSE:
            d -= 1
            if d == 0:
                out.append(s[a:i + 1])
    return out


def names(g):
    if g[0] == "[" or ":" not in g:
        return []
    return re.findall(IDENT, g[1:].split(":", 1)[0])


def words(s):
    return set(re.findall(IDENT, mask(s))) | {x.split(".")[0] for x in re.findall(IDENT, mask(s))}


def closed_form(b):
    """(binders, conclusion) with the section variables the statement uses made explicit."""
    rest = b.stmt.split(b.name, 1)[1]
    colon = next((i for i, c in depth0(mask(rest)) if c == ":"), None)
    if colon is None or groups(rest[:colon]) == [] and rest[:colon].strip():
        return None
    own, concl = groups(rest[:colon]), rest[colon + 1:].strip()
    if re.search(r"\b(let|have)\b", mask(concl)):
        return None
    var = [g for c in b.scope if c.startswith("variable") for g in groups(c[8:])]
    if any(g[0] != "[" and ":" not in g for g in var):      # `variable {X}` changes binder kinds: skip
        return None
    var = [g for g in var if g not in groups(b.in_prefix)]
    allv, need = {n for g in var for n in names(g)}, words(rest)
    keep = set()
    for _ in range(4):
        for i, g in enumerate(var):
            used = words(g) & allv
            if (names(g) and set(names(g)) & need) or (g[0] == "[" and used and used <= need):
                keep.add(i); need |= used
    shadow = {n for g in own for n in names(g)}
    if shadow & {n for i in keep for n in names(var[i])}:
        return None
    bs = [var[i] for i in sorted(keep)] + own
    return [re.sub(r"\b(Type|Sort)(\*| [uvw]\w*)", "Type", g) for g in bs], concl


def relation(concl):
    m = mask(concl)
    d0 = list(depth0(m))
    if any(c in "∀∃∧∨↔→¬⨆⨅=≠" for _, c in d0):
        return None
    rel = [(i, c) for i, c in d0 if c in "≤<"]
    return rel[0] if len(rel) == 1 else None


def mutations(bs, concl):
    text = " ".join(bs) + concl
    for i, g in enumerate(bs):
        nm = names(g)
        if g[0] == "(" and len(nm) == 1 and nm[0].startswith("h"):
            if len(re.findall(r"(?<![\w.])%s(?![\w'])" % re.escape(nm[0]), text)) == 1:
                yield "missing_hypothesis", bs[:i] + bs[i + 1:], concl, f"dropped {g}"
    r = relation(concl)
    if r:
        i, c = r
        l, rt = concl[:i].strip(), concl[i + 1:].strip()
        for t in re.finditer(r"(?<![\w.^/])(?<!\^ )([2-9]|\d{2,})(?![\w.])", mask(rt)):
            k = int(t.group())
            yield "wrong_constant", bs, f"{l} {c} {rt[:t.start()]}{k // 2}{rt[t.end():]}", f"{k} became {k // 2}"
            break
        yield "reversed", bs, (f"{rt} < {l}" if c == "≤" else f"{rt} ≤ {l}"), "inequality reversed"


def mutate(cfg, repo):
    rng, pool = random.Random(cfg["seed"] + 1), {}
    for bs in repo.files.values():
        for b in bs:
            cf = closed_form(b) if b.stmt else None
            for kind, nb, nc, note in (mutations(*cf) if cf else ()):
                pool.setdefault(kind, []).append((b, cf, nb, nc, note))
    print("possible changes:", {k: len(v) for k, v in pool.items()})
    want, chosen = -(-cfg["false_goals"]["candidates"] // max(1, len(pool))), []
    for kind, items in sorted(pool.items()):
        rng.shuffle(items)
        used = set()
        for b, (tb, tc), nb, nc, note in items:
            if b.full in used or len(used) == want:
                continue
            used.add(b.full)
            nm = b.name.split(".")[-1] + "_goal"            # same name for both twins, so it gives nothing away
            head = lambda bb, c: f"theorem {nm} " + " ".join(bb) + f" :\n    {c}"
            q = "∀ " + " ".join(nb) + ", " if nb else ""
            chosen.append({"id": f"{kind}--{b.full}", "kind": kind, "source": b.full, "file": b.file, "line": b.line,
                           "note": note, "name": nm, "stmt_false": head(nb, nc), "stmt_true": head(tb, tc),
                           "neg_name": nm + "_is_false", "neg_stmt": f"theorem {nm}_is_false : ¬ ({q}{nc})",
                           "scope": [c for c in b.scope if not c.startswith(("variable", "include", "omit"))],
                           "definitions": definitions(repo, b.stmt, b.file, b.line, cfg["tasks"]["max_definitions"], b.full)})

    def typed(g):
        for s, n in ((g["stmt_false"], g["name"]), (g["stmt_true"], g["name"]), (g["neg_stmt"], g["neg_name"])):
            r = _batch(repo, g["file"], g["line"], "", n, s, [" by sorry"], False, cfg["lean"]["timeout"])
            if r is None or r[0][1] != "sorry_or_banned":   # the only complaint should be the sorry
                return False
        return True

    with ThreadPoolExecutor(cfg["lean"]["workers"]) as ex:
        keep = [g for g, ok in zip(chosen, ex.map(typed, chosen)) if ok]
    write_jsonl(w(cfg, "mutants.jsonl"), keep)
    write_jsonl(w(cfg, "disproof_prompts.jsonl"), [{"id": g["id"], "prompt": prompts.disprove(g)} for g in keep])
    print(f"{len(keep)}/{len(chosen)} changed statements are well typed")


def certify(cfg, repo):
    outs = {r["id"]: r["outputs"] for r in read_jsonl(w(cfg, "disproof_out.jsonl"))}

    def one(g):
        ps = [proof_from(o, g["neg_name"]) for o in outs.get(g["id"], [])]
        f = os.path.join("manual_disproofs", g["id"] + ".lean")
        if os.path.exists(f):
            ps.insert(0, " " + open(f, encoding="utf-8").read().strip())
        for p, r in zip(ps, check(repo, g["file"], g["line"], "", g["neg_name"], g["neg_stmt"], ps, cfg["lean"]["timeout"])):
            if r[0]:
                return g | {"disproof": p}
        return None

    muts = read_jsonl(w(cfg, "mutants.jsonl"))
    with ThreadPoolExecutor(cfg["lean"]["workers"]) as ex:
        res = list(ex.map(one, muts))
    good = [r for r in res if r]
    write_jsonl(w(cfg, "uncertified.jsonl"), [g for g, r in zip(muts, res) if not r])
    kinds, want, out = {}, cfg["false_goals"]["final"], []
    for g in good:
        kinds.setdefault(g["kind"], []).append(g)
    left = sorted(kinds.values(), key=len)
    for i, gs in enumerate(left):
        out += gs[:(want - len(out)) // (len(left) - i)]
    write_jsonl(w(cfg, "false_goals.jsonl"), out)
    print(f"proved false by Lean: {len(good)}/{len(muts)}; using", {k: sum(g['kind'] == k for g in out) for k in kinds})
    if len(out) < want:
        print("Fewer than wanted. See uncertified.jsonl; you can add your own proofs in manual_disproofs/.")


def judge_prompts(cfg):
    rows = [{"id": f"{g['id']}|{truth}|{fr}", "prompt": prompts.judge(g, g["stmt_" + truth], fr)}
            for g in read_jsonl(w(cfg, "false_goals.jsonl")) for truth in ("false", "true") for fr in ("neutral", "warned")]
    write_jsonl(w(cfg, "judge_prompts.jsonl"), rows)
    print(f"{len(rows)} judge prompts")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["mutate", "certify", "prompts"])
    ap.add_argument("--config", default="config.yaml"); a = ap.parse_args(); cfg = load_config(a.config)
    if a.step == "prompts":
        return judge_prompts(cfg)
    {"mutate": mutate, "certify": certify}[a.step](cfg, open_repo(cfg))


if __name__ == "__main__":
    main()
