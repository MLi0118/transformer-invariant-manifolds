import os
import sys
import pytest
import torch
sys.path.insert(0, os.path.dirname(__file__))
from make_toy import make                                                    # noqa: E402
from dermatch import prompts                                                 # noqa: E402
from dermatch.core import Net, averaging, check_against_hf, transverse_basis  # noqa: E402
from dermatch.matching import shared_layerwise                               # noqa: E402
from dermatch.reduced import Reduction, features, fit, rollout, step         # noqa: E402
from dermatch.run import load_model, pick_anchors                            # noqa: E402
from dermatch.transverse import (compose, frobenius_root, frobenius_sq, model_matrices, model_transverse, norms,  # noqa: E402
                                 true_transverse)
F = torch.float64


@pytest.fixture(scope="session", params=["neo", "gpt2"])
def world(request, tmp_path_factory):
    d = tmp_path_factory.mktemp("toy")
    make(str(d), [t for v in prompts.load().values() for t in v])
    hf, tok = load_model(f"{d}/{request.param}")
    net = Net(hf)
    ids = prompts.split(prompts.load(per_family=6), {"train": 20, "val": 5, "test": 5}, tok, 12, 0)
    return hf, net, ids, net.run(net.embed(ids["train"]))


def rand_model(L=3, r=5):
    g = torch.Generator().manual_seed(0)
    return {"W": 0.3 * torch.randn(L, 4, r, r, generator=g, dtype=F), "b": 0.3 * torch.randn(L, r, generator=g, dtype=F)}


def dense(C, k):
    S = averaging(k)
    return sum(torch.kron(torch.linalg.matrix_power(S, j).contiguous(), C[j].T.contiguous()) for j in range(len(C)))


def test_forward_matches_hugging_face(world):
    hf, net, ids, _ = world
    assert check_against_hf(net, hf, ids["test"][:3]) < 1e-6


def test_true_transverse_matches_autograd(world):
    _, net, _, X = world
    k, red = 6, Reduction(X, 4)
    z, Q = red.down(X[0, 0, 3:5]), transverse_basis(k)
    C = true_transverse(net, red, red.up(z))[0]
    f = lambda Y: Q.T @ red.down(net.run(red.up(Y)[None], keep=False)[0])
    for a in range(2):
        J = torch.autograd.functional.jacobian(f, z[a].expand(k, -1).clone())
        J = torch.einsum("abcd,ce->abed", J, Q).reshape(20, 20)
        assert torch.allclose(J, dense(C[a], k), atol=1e-10)
        assert abs(norms(C[a:a + 1], k).item() / torch.linalg.matrix_norm(J, 2).item() - 1) < 1e-6


def test_fitted_transverse_matches_autograd():
    m, k = rand_model(), 5
    u, Q = torch.randn(1, 5, dtype=F), transverse_basis(k)
    J = torch.autograd.functional.jacobian(lambda Y: Q.T @ rollout(m, Y)[-1], u.expand(k, -1).clone())
    assert torch.allclose(torch.einsum("abcd,ce->abed", J, Q).reshape(20, 20), dense(model_transverse(m, u)[0], k), atol=1e-10)


def test_full_dimension_projection_is_exact(world):
    _, net, _, X = world
    red = Reduction(X, net.d - 1)
    C, A, K, _ = true_transverse(net, red, red.up(red.down(X[0, 0, :3])))
    assert (norms(compose(list(A.unbind(1)), list(K.unbind(1))) - C, 12) / norms(C, 12)).max() < 1e-9


def test_frobenius_identity():
    C = torch.randn(2, 4, 3, 3, dtype=F)
    want = torch.stack([dense(c, 6).pow(2).sum() for c in C])
    assert torch.allclose(frobenius_sq(C, frobenius_root(6, 3, "cpu", F)), want)


def test_fit_recovers_a_model_of_its_own_class():
    m = rand_model(r=3)
    Z = rollout(m, torch.randn(400, 12, 3, dtype=F))
    f = fit(Z, 1e-9, 0)
    assert torch.allclose(f["W"], m["W"], atol=1e-4) and torch.allclose(f["b"], m["b"], atol=1e-4)


def test_model_is_causal_and_keeps_consensus():
    m, Z = rand_model(), torch.randn(2, 7, 5, dtype=F)
    Y = Z.clone(); Y[:, 4:] += 1
    assert torch.allclose(rollout(m, Z)[-1][:, :4], rollout(m, Y)[-1][:, :4])
    c = rollout(m, Z[:, :1].expand(-1, 7, -1))[-1]
    assert torch.allclose(c, c[:, :1].expand_as(c)) and features(Z).shape == (2, 7, 4, 5) and step(m, 0, Z).shape == Z.shape


def test_anchor_splits_share_no_token(world):
    ids = world[2]
    p = pick_anchors(ids, {"train": 50, "val": 10, "test": 10}, 0)
    t = {s: {int(ids[s][a, b]) for a, b in v} for s, v in p.items()}
    assert all(t.values()) and not (t["train"] & t["test"] or t["train"] & t["val"] or t["val"] & t["test"])
    assert len(p["train"]) >= 40


def test_shared_layerwise_recovers_shared_matrices():
    m = rand_model(L=1, r=4)
    u = torch.randn(60, 4, dtype=F)
    A, K = model_matrices(m, u)
    nxt = u + m["b"][0] + u @ m["W"][0, :3].sum(0) + torch.tanh(u) @ m["W"][0, 3]
    s = shared_layerwise(torch.stack(A, 1), torch.stack(K, 1), torch.stack([u, nxt], 1))
    assert torch.allclose(s["W"][0, 0], m["W"][0, 0], atol=1e-3) and torch.allclose(s["W"][0, 3], m["W"][0, 3], atol=1e-3)


def test_joint_training_is_stable_with_large_feature_means():
    """Zeroing coefficients must not shift predictions, even when features sit far from zero."""
    from dermatch.matching import train
    m = rand_model(r=3)
    m["b"] = m["b"] + 5
    torch.manual_seed(0)
    Z = rollout(m, 3 + 0.1 * torch.randn(80, 12, 3, dtype=F))
    Z = Z + 0.05 * torch.randn_like(Z)
    u = Z[0].reshape(-1, 3)[:20]
    cfg = {"steps": 200, "lr": 1e-3, "batch_anchors": 20, "threshold": 0.02}
    for lam in (0, 1.0):
        log = train(fit(Z, 1e-3, 0), Z, u, model_transverse(m, u), 12, lam, cfg, 0)["loss"]
        assert max(log) <= 2 * log[0] and log[-1] <= 1.1 * log[0]
