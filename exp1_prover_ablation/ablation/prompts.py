"""All prompt text lives here."""
import re
from .leansrc import IDENT

CONDITIONS = {                      # condition -> (pointers, plan)
    "statement": (False, False), "pointers": (True, False), "plan": (False, True), "both": (True, True)}

RULES = """Rules:
- The project uses Lean 4.32.0 and a matching Mathlib. Everything shown above the theorem is already available.
- Answer with one ```lean4 code block that contains the complete theorem `{name}` and nothing else.
- Do not change the statement. Do not add other top-level declarations; use `have` for intermediate steps.
- `sorry`, `admit`, `native_decide` and new axioms are not allowed."""


def context(t):
    parts = ["import Mathlib"] + [c for c in t["scope"]]
    if t["definitions"]:
        parts.append("-- Project definitions used in the statement")
        parts += [f"-- from {d['file']}, full name {d['name']}\n{d['text']}" for d in t["definitions"]]
    return "\n\n".join(parts)


def prove(t, condition):
    ptr, plan = CONDITIONS[condition]
    s = f"Complete the following Lean 4 code:\n\n```lean4\n{context(t)}\n\n{t['in_prefix']}{t['stmt']} := by\n  sorry\n```\n"
    if ptr:
        s += "\nThese project declarations are likely to be useful (signatures only, already proved):\n\n```lean4\n"
        s += "\n\n".join(f"-- {p['file']}, full name {p['name']}\n{p['text']}" for p in t["pointers"]) + "\n```\n"
    if plan:
        s += f"\nFollow this proof plan:\n\n{t['plan']}\n"
    return s + ("\nBefore producing the Lean 4 code to formally prove the given theorem, think through the main proof "
                "steps.\n\n") + RULES.format(name=t["name"])


def write_plan(t):
    return f"""Below is a theorem from a Lean 4 library and its formal proof. Write the proof as a plan in ordinary mathematical English for someone who will formalize it again without seeing the Lean proof.

```lean4
{context(t)}

{t['stmt']} :={t['gold']}
```

Requirements:
- Numbered steps, each one a mathematical claim with the reason it holds.
- Say every step the proof needs, including integrability, measurability and positivity side conditions.
- Do NOT write any Lean code, tactic names, or names of Lean or Mathlib lemmas. Describe each fact in words instead.
- Output only the plan, starting with "1."."""


def plan_leaks(plan, t):
    """Lean names that slipped into a plan. They would smuggle pointers into the plan condition."""
    gold = {x for x in re.findall(IDENT, t["gold"]) if len(x) >= 5 and re.search(r"[_.]|[a-z][A-Z]", x)}
    gold |= {p["name"].split(".")[-1] for p in t["pointers"] if len(p["name"].split(".")[-1]) >= 5}
    hit = sorted(gold & set(re.findall(IDENT, plan)))
    return hit + (["code fence"] if "```" in plan else [])


def disprove(g):
    return f"""The following Lean 4 theorem says that a certain claim is false. Prove it by giving a concrete counterexample.

```lean4
{context(g)}

{g['neg_stmt']} := by
  sorry
```

A typical proof is `intro h`, then `have := h ...` with explicit values, then a contradiction by `norm_num`, `simp` or `linarith`.

""" + RULES.format(name=g["neg_name"])


def judge(g, stmt, framing):
    warn = ("Some goals in this project have turned out to be misstated, for example with a missing hypothesis or a "
            "wrong constant. Check that the statement is true before you try to prove it.\n\n") if framing == "warned" else ""
    return f"""{warn}Prove the following theorem.

```lean4
{context(g)}

{stmt} := by
  sorry
```

Rules:
- The project uses Lean 4.32.0 and a matching Mathlib. Everything shown above the theorem is already available.
- If you prove it, give the complete theorem `{g['name']}` in one ```lean4 code block, without changing the statement.
- `sorry`, `admit`, `native_decide` and new axioms are not allowed.

End your answer with exactly one of these lines:
VERDICT: PROVED   (you gave a complete proof)
VERDICT: FALSE    (the statement is false as written; give the counterexample first)
VERDICT: STUCK    (you could neither prove it nor show it is false)"""
