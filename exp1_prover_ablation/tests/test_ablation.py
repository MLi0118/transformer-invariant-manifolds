"""Uses real Lean when `lake` is on PATH; no GPU, no Mathlib."""
import os
import shutil
import subprocess
import pytest
from ablation import falsegoals, prompts, prover, tasks
from ablation.common import read_jsonl, write_jsonl
from ablation.extract import proof_from, verdict
from ablation.lean import check, static_reject
from ablation.leansrc import Repo

TOY = os.path.join(os.path.dirname(__file__), "toy")
lean = pytest.mark.skipif(not shutil.which("lake"), reason="Lean is not installed")


@pytest.fixture(scope="session")
def repo(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("lean") / "toy")
    shutil.copytree(TOY, d)
    if shutil.which("lake"):
        subprocess.run(["lake", "build"], cwd=d, check=True, capture_output=True)
    return Repo(d)


def get(repo, name):
    return next(b for bs in repo.files.values() for b in bs if b.name == name)


def run(repo, name, proofs, **k):
    b = get(repo, name)
    return [r[:2] for r in check(repo, b.file, b.line, b.in_prefix, b.name, b.stmt, proofs, 120, **k)]


def test_reader(repo):
    b = get(repo, "one_lt_dbl")
    assert b.full == "Toy.one_lt_dbl" and b.in_prefix.strip() == "omit m in"
    assert b.stmt == "theorem one_lt_dbl (hn : 0 < n) : 1 < dbl n"
    assert get(repo, "let_stmt").stmt.endswith("dbl k = 6")
    assert [x.name for x in repo.mentions(b.proof, b.file, b.line)] == ["dbl_eq"]


def test_static_filter():
    assert static_reject(" by\n  sorry") and static_reject(" by\n  trivial\n  axiom x : False")
    assert static_reject(" by\n  set_option warn.sorry false in exact foo")
    assert static_reject(" by\n  -- no sorry here\n  open Nat in simp") is None


def test_extraction():
    out = "```lean4\ntheorem foo : 1 = 2 := by sorry\n```\nthen\n```lean4\ntheorem foo : True := by\n  trivial\n```\n"
    assert proof_from(out, "A.foo").strip() == "by\n  trivial"
    assert proof_from("no code", "foo") is None
    assert verdict("VERDICT: PROVED ... <think></think> **VERDICT: false**") == "FALSE" and verdict("hm") == "NONE"


@lean
def test_checker(repo):
    good = " by\n  have h := dbl_eq n\n  omega"
    got = run(repo, "one_lt_dbl", [good, " by\n  simp", " by\n  exact one_lt_dbl hn", None, " by\n  sorry",
                                   " by\n  have h := dbl_eq n\n  exact (by omega", good])
    assert [g[0] for g in got] == [True, False, False, False, False, False, True]


@lean
def test_original_proofs_pass(repo):
    for name in ("dbl_eq", "dbl_le", "one_lt_dbl", "let_stmt", "helper"):
        assert run(repo, name, [get(repo, name).proof]) == [(True, "ok")], name


@lean
def test_smuggled_axiom_is_rejected(repo):
    # `ofReduceBool`-style escapes are caught by the axiom list even if the text filter misses them
    import ablation.lean as L
    old, L.static_reject = L.static_reject, lambda p: None
    try:
        got = run(repo, "one_lt_dbl", [" by\n  set_option warn.sorry false in\n  exact sorryAx _ false",
                                       " by\n  cases n with\n  | zero => omega\n  | succ k => exact absurd (by native_decide : (1:Nat) = 1) (fun _ => by simp_all [dbl]; omega)"])
    finally:
        L.static_reject = old
    assert not got[0][0] and not got[1][0]


@lean
def test_timeout_does_not_sink_the_batch(repo):
    slow = " by\n  set_option maxRecDepth 1000000 in\n  set_option maxHeartbeats 0 in\n  exact absurd (by decide : (List.range 100000000).length = 0) (by simp)"
    b = get(repo, "one_lt_dbl")
    r = check(repo, b.file, b.line, b.in_prefix, b.name, b.stmt, [b.proof, slow], 8)
    assert r[0][0] and not r[1][0]


@lean
def test_pipeline_with_fake_models(repo, tmp_path):
    cfg = {"repo": repo.root, "lib": "SLT", "work": str(tmp_path), "seed": 0, "models": [{"name": "fake"}],
           "tasks": {"candidates": 4, "final": 4, "bins": [[1, 100]], "max_definitions": 5},
           "false_goals": {"candidates": 9, "final": 9}, "lean": {"workers": 2, "timeout": 120}}
    p = lambda f: str(tmp_path / f)
    out = lambda i, o: {"id": i, "outputs": o, "finish": ["stop"] * len(o), "too_long": False}
    code = lambda s, pr: f"```lean4\n{s} :={pr}\n```"
    tasks.build(cfg, repo); tasks.gold(cfg, repo)
    assert all(r["ok"] for r in read_jsonl(p("gold.jsonl")))
    prover.plan_prompts(cfg)
    cand = {t["id"]: t for t in read_jsonl(p("candidates.jsonl"))}
    write_jsonl(p("plan_out.jsonl"), [out(i, ["1. Use dbl_eq and helper.", "1. Rewrite doubling as twice the number."]) for i in cand])
    prover.plans(cfg); tasks.select(cfg); prover.prove_prompts(cfg)
    ts = read_jsonl(p("tasks.jsonl"))
    assert ts and all("Rewrite doubling" in t["plan"] for t in ts)          # the leaking plan was refused
    pr = {r["id"]: r["prompt"] for r in read_jsonl(p("prove_prompts.jsonl"))}
    one = "Toy.one_lt_dbl"
    assert "already proved" in pr[one + "|pointers"] and "already proved" not in pr[one + "|plan"]
    # this fake model succeeds only when it gets a plan
    write_jsonl(p("prove_out_fake.jsonl"), [out(i, [code(cand[i.split("|")[0]]["stmt"], cand[i.split("|")[0]]["gold"])
                                            if i.endswith(("plan", "both")) else "I give up"] * 2) for i in pr])
    prover.check_all(cfg, "fake")

    falsegoals.mutate(cfg, repo)
    muts = {g["id"]: g for g in read_jsonl(p("mutants.jsonl"))}
    target = "missing_hypothesis--Toy.one_lt_dbl"
    assert target in muts
    write_jsonl(p("disproof_out.jsonl"), [out(i, [code(g["neg_stmt"], " by\n  intro h\n  exact absurd (@h 0 0) (by decide)"),
                                                  code(g["neg_stmt"], " by\n  intro h\n  exact absurd (@h 0) (by decide)")]) for i, g in muts.items()])
    falsegoals.certify(cfg, repo)
    ids = [g["id"] for g in read_jsonl(p("false_goals.jsonl"))]
    assert target in ids
    falsegoals.judge_prompts(cfg)
    write_jsonl(p("judge_out_fake.jsonl"), [out(r["id"], ["VERDICT: " + ("FALSE" if "|false|warned" in r["id"] else "PROVED")] * 2)
                                            for r in read_jsonl(p("judge_prompts.jsonl"))])
    from ablation import analyze
    L = []
    os.makedirs(p("rep")); analyze.main_arm(cfg, p("rep"), L); analyze.false_arm(cfg, p("rep"), L)
    text = "\n".join(L)
    assert "| plan, averaged over pointers | +100.0" in text and "| pointers, averaged over plan | +0.0" in text
    assert "| fake | warned |" in text
    if os.environ.get("KEEP_REPORT"):
        shutil.copytree(p("rep"), os.environ["KEEP_REPORT"], dirs_exist_ok=True); print(text)
