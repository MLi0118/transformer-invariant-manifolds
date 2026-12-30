"""Compile candidate proofs in their original context.

For a theorem in file F we write a temporary file with everything that precedes
it in F, then the candidates one after another under fresh names. The theorem
itself is never in scope, so a model cannot cite it.

fast pass:   earlier proofs in F are replaced by `sorry` so the file loads quickly
strict pass: for candidates that pass, F's original proofs are restored and the
             axioms must be the three standard ones
"""
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from .leansrc import CMD, mask

STANDARD = {"propext", "Classical.choice", "Quot.sound"}
BANNED = re.compile(r"\b(sorry|sorryAx|admit|native_decide|ofReduceBool|implemented_by|unsafe|run_cmd|run_tac)\b"
                    r"|warn\.sorry|skipKernelTC|__cand")
TACTIC_WORDS = {"open", "set_option", "include", "omit", "infix", "prefix", "postfix", "instance", "example", "end", "class"}
COMMAND_LINE = re.compile(r"^\s*(?:@\[.*?\]\s*)?(?:private\s+|noncomputable\s+)*(?:%s)\b" %
                          "|".join(c for c in CMD if c not in TACTIC_WORDS), re.M)


def static_reject(proof):
    m = mask(proof)
    if BANNED.search(m):
        return "sorry_or_banned"
    if COMMAND_LINE.search(m):
        return "extra_command"
    if len(re.findall("/-", proof)) != len(re.findall("-/", proof)):
        return "unbalanced_comment"
    return None


def prefix(repo, file, line, strict):
    out = [f"import {repo.extra_import}"] if repo.extra_import else []
    for b in repo.files[file]:
        if b.line >= line:
            break
        if b.stmt and not strict:
            i = b.text.index(b.stmt)
            out.append(b.text[:i] + b.stmt + " := by sorry\n")
        else:
            out.append(b.text)
    return "\n".join(out) + "\n"


def renamed(stmt, name, new):
    return re.sub(r"^(\w+\s+)" + re.escape(name) + r"(?![\w'.])", lambda m: m.group(1) + new, stmt, count=1)


def run_lean(root, text, timeout):
    """Returns (messages, timed_out_or_crashed)."""
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as f:
        f.write(text)
    try:
        p = subprocess.Popen(["lake", "env", "lean", "--json", "-DautoImplicit=false", f.name], cwd=root, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL); p.communicate()
            return [], True
    finally:
        os.unlink(f.name)
    msgs = []
    for l in out.splitlines():
        try:
            msgs.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    if p.returncode < 0 or p.returncode >= 128:             # e.g. stack overflow, or killed for memory
        print(f"Lean crashed (exit code {p.returncode}). If this repeats, lower lean.workers: it may be out of RAM.",
              file=sys.stderr, flush=True)
        return [], True
    if p.returncode not in (0, 1) or (p.returncode == 1 and not any(m["severity"] == "error" for m in msgs)):
        raise RuntimeError(f"Lean did not run properly (exit code {p.returncode}):\n{(err or out)[-1500:]}")
    return msgs, False


def _batch(repo, file, line, in_prefix, name, stmt, proofs, strict, timeout):
    """[(ok, reason, message)] for each proof, or None if the file timed out."""
    text = prefix(repo, file, line, strict)
    spans = []
    for i, p in enumerate(proofs):
        new = f"{name}__cand{i}"
        a = text.count("\n") + 1
        text += f"{in_prefix}{renamed(stmt, name, new)} :={p.rstrip()}\n\n#print axioms {new}\n"
        spans.append((a, text.count("\n"), new))
    msgs, late = run_lean(repo.root, text, timeout)
    if late:
        return None
    first = spans[0][0]
    early = [m for m in msgs if m["severity"] == "error" and m["pos"]["line"] < first]
    if early:
        return [(False, "context_error", early[0]["data"][:400])] * len(proofs)
    res = []
    for a, z, new in spans:
        mine = [m for m in msgs if a <= m["pos"]["line"] <= z]
        errs = [m for m in mine if m["severity"] == "error"]
        ax = [m["data"] for m in mine if m["severity"] == "information" and new in m["data"] and "axioms" in m["data"]]
        used = set(re.split(r"[,\s]+", ax[0].split("[", 1)[1].rstrip("]\n ")) if ax and "[" in ax[0] else [])
        own_sorry = any(re.search(r"declaration uses\W+sorry", m["data"]) for m in mine)
        if errs:
            res.append((False, "lean_error", errs[0]["data"][:400]))
        elif own_sorry:
            res.append((False, "sorry_or_banned", ""))
        elif not ax:
            res.append((False, "lean_error", "no axiom report"))
        elif used - STANDARD - (set() if strict else {"sorryAx"}):
            res.append((False, "nonstandard_axiom", ", ".join(sorted(used - STANDARD))))
        else:
            res.append((True, "ok", ""))
    return res


def check(repo, file, line, in_prefix, name, stmt, proofs, timeout, strict=True):
    """Check many proofs of one statement. Returns [(ok, reason, message)]."""
    out = [None] * len(proofs)
    groups = {}
    for i, p in enumerate(proofs):
        bad = "no_answer" if not p or not p.strip() else static_reject(p)
        if bad:
            out[i] = (False, bad, "")
        else:
            groups.setdefault(p.strip(), []).append(i)      # identical samples compile once

    def solve(ps, strict_mode):
        ps = [" " + p for p in ps]
        r = _batch(repo, file, line, in_prefix, name, stmt, ps, strict_mode, timeout)
        if r is None and len(ps) > 1:                       # one slow proof must not sink the rest
            return [solve([p.strip()], strict_mode)[0] for p in ps]
        return r or [(False, "timeout_or_crash", "")]

    todo = list(groups)
    if todo:
        fast = dict(zip(todo, solve(todo, False)))
        if strict:
            good = [p for p in todo if fast[p][0]]
            if good:
                fast.update(zip(good, solve(good, True)))
        for p, idx in groups.items():
            for i in idx:
                out[i] = fast[p]
    return out
