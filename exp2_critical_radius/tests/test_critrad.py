import math
import torch
from critrad.models import MODELS, make_teacher
from critrad.optim import BatchedAdam
from critrad.radius import Pool, estimate_pool
from critrad.erm import fit_all


def setup(name, n=64, d=8, w=8):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, d, generator=g)
    m = MODELS[name](d_in=d, width=w, tokens=2, heads=2)
    t, f = make_teacher(m, x, g)
    return g, x, m, t, f


def test_teacher_has_unit_norm():
    for name in MODELS:
        _, _, _, _, f = setup(name)
        assert abs(f.pow(2).mean().item() - 1) < 1e-4


def test_copies_do_not_interact():
    """Training B copies together equals training each alone."""
    for name in MODELS:
        g, x, m, _, _ = setup(name)
        p, y = m.init(3, g, "cpu"), torch.randn(3, 64, generator=g)
        def train(p, y):
            o = BatchedAdam(p, 1e-2)
            for _ in range(5):
                o.step((m.forward(o.p, x) - y).pow(2).mean(1))
            return m.forward(o.p, x).detach()
        both = train(p, y)
        for i in range(3):
            assert torch.allclose(both[i], train({k: v[i:i+1] for k, v in p.items()}, y[i:i+1])[0], atol=1e-4)


def test_star_curve_is_nonincreasing():
    g = torch.Generator().manual_seed(1)
    pool = Pool(torch.randn(5, 2, 30, generator=g), torch.rand(5, 2, 30, generator=g) + .01)
    v = [pool.star(d).mean().item() / d for d in (.01, .1, .5, 1., 5.)]
    assert all(a >= b - 1e-12 for a, b in zip(v, v[1:]))


def test_critical_radius_solves_the_equation():
    pool = Pool(torch.full((4, 2, 1), .3), torch.ones(4, 2, 1))     # G(d) = .3 min(1, d)
    assert abs(pool.critical_radius(.5) - .3) < 1e-6                # .3 d = d^2/(2*.5)


def test_linear_control_matches_closed_form():
    g, x, m, t, f = setup("linear", n=128)
    noise = torch.randn(6, 128, generator=g)
    pool, _, _ = estimate_pool(m, x, t, f, noise, [.1, .5, 2.], 2, 400, .02, g, 100)
    Q, _ = torch.linalg.qr(x)
    exact = 2 * .5 * (noise @ Q).norm(dim=1).mean().item() / math.sqrt(128)
    got = pool.critical_radius(.5)
    assert got <= exact * 1.0001 and got > .99 * exact      # a lower bound, and tight
    fits = fit_all(m, x, t, f, noise, [.5], 2, 600, .02, g, 100)
    ex = .25 * (noise @ Q).pow(2).sum(1) / 128
    for r in fits:
        assert abs(r["error"] / ex[r["draw"]].item() - 1) < .02 and r["beats_truth"]
