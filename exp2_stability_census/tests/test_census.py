import math
import os
import sys
import pytest
import torch
import yaml
sys.path.insert(0, os.path.dirname(__file__))
from make_toy import make                                                    # noqa: E402
from census import measure                                                   # noqa: E402
from census.core import Net, averaging, center, check_against_hf, transverse_basis  # noqa: E402
from census.source import networks, opened, windows                          # noqa: E402


@pytest.fixture(scope="session")
def toy(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("toy")); make(d, runs=1)
    return d


@pytest.fixture(scope="session", params=["run0/checkpoint-1000", "neo"])
def world(request, toy):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{toy}/tokenizer")
    with opened({"path": f"{toy}/{request.param}", "revision": None}, False) as hf:
        net = Net(hf)
        ids = windows({"file": f"{toy}/text.txt"}, tok, 20, 6)
        assert check_against_hf(net, hf, ids) < 1e-6
    return net, ids


def test_steps_map_to_the_nearest_saved_one(toy):
    cfg = {"text": {}, "runs": [{"name": "a", "size": "small", "path": f"{toy}/run0", "steps": [0, 70, 130, 900]},
                                {"name": "b", "size": "reference", "path": f"{toy}/neo"}]}
    assert [n["step"] for n in networks(cfg)] == [0, 100, 1000, None]


def test_stability_matches_autograd(world):
    net, ids = world
    n, r = 5, 4
    mu, P, _ = measure.pca(net, ids, r)
    u = net.embed(ids)[0, 2:4]
    got = measure.stability(net, u, [n], mu, P, 1, 200)
    Q, cen = transverse_basis(n), torch.eye(net.d, dtype=torch.float64) - 1 / net.d
    for a in range(2):
        J = torch.autograd.functional.jacobian(lambda X: net.run(X[None], keep=False)[0], u[a].expand(n, -1).clone())
        full = torch.einsum("ai,ijkl,kb,jm,le->ambe", Q.T, J, Q, cen, cen).reshape((n - 1) * net.d, -1)
        assert abs(got[f"q_full_{n}"][a] / torch.linalg.matrix_norm(full, 2).item() - 1) < 1e-5
        rms = (full.pow(2).sum() / ((n - 1) * (net.d - 1))).sqrt().item()
        assert abs(got[f"typical_{n}"][a] / rms - 1) < 0.25                  # a random estimate
        lift = mu + (center(u[a]) - mu) @ P @ P.T
        J = torch.autograd.functional.jacobian(lambda X: net.run(X[None], keep=False)[0], lift.expand(n, -1).clone())
        red = torch.einsum("ai,ijkl,kb,jm,le->ambe", Q.T, J, Q, P, P).reshape((n - 1) * r, -1)
        assert abs(got[f"q_pca_{n}"][a] / torch.linalg.matrix_norm(red, 2).item() - 1) < 1e-5


def test_adjoint(world):
    net, ids = world
    _, B, D = net.consensus_derivatives(net.embed(ids)[:, 3])
    S = averaging(7)
    H, Y = torch.randn(2, len(ids), 6, net.d, dtype=torch.float64)
    a = (measure.apply_stack(B, D, S, H) * Y).flatten(1).sum(1)
    assert torch.allclose(a, (H * measure.adjoint_stack(B, D, S, Y)).flatten(1).sum(1))


def test_local_prediction_error_vanishes_linearly(world):
    net, ids = world
    p = measure.path(net, ids[:3], 13, 0.1, 4)
    e = torch.tensor(p["error"])
    assert (e[:, 0] < 0.05).all() and ((e[:, 1] / e[:, 0]).log() / math.log(p["t"][1] / p["t"][0]) - 1).abs().max() < 0.2
    g = torch.tensor(p["gain"])[:, 0] / torch.tensor(p["predicted_gain"])
    assert (g - 1).abs().max() < 0.05


def test_layer_bound_of_theorem_6_holds(world):
    """Inequality (20) of the paper with our operator-norm constants."""
    net, ids = world
    phi, an = measure.layer_bounds(net)
    X = net.embed(ids)
    for l in range(net.L):
        y, a = net.attn(l, X, weights=True)
        mid = X + y
        Y = mid + net.mlp(l, mid)
        al = math.sqrt(net.d) * torch.einsum("bhij,h->bij", a, an[l])
        R = torch.minimum(center(X).norm(dim=-1).amin(1), center(mid).norm(dim=-1).amin(1))[:, None]
        xi = lambda Z: (center(Z) - center(Z)[:, :1]).norm(dim=-1)
        w = al.tril(-1); w[:, :, 0] = 0
        rhs = (1 + phi[l] / R) * ((1 + al.diagonal(dim1=1, dim2=2) / R) * xi(X) + torch.einsum("bij,bj->bi", w, xi(X)) / R)
        assert (xi(Y) <= rhs * (1 + 1e-9)).all()
        X = Y


def test_config_is_consistent():
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config.yaml")))
    assert len(cfg["runs"]) == 17 and sum(bool(r.get("steps")) for r in cfg["runs"]) == 10
    assert max(cfg["anchor_lengths"]) <= 256                                 # GPT-Neo's local attention window
