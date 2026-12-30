"""The reduced coordinates (5) and the causal sparse model (6)-(7) of the paper.

A model is a dict {"W": [L, 4, r, r], "b": [L, r]}; W[l] = (W_{l,1}, ..., W_{l,4})
multiplies (z_i, m_i, g_i, tanh z_i), row vectors on the left.
"""
import math
import torch
from .core import center


class Reduction:
    """One affine map z = (C_d x - mu) P / s for every layer and position."""

    def __init__(self, states, r):
        """states: [..., d] training token vectors."""
        x = center(states).reshape(-1, states.shape[-1])
        self.mu = x.mean(0)
        cov = (x - self.mu).T @ (x - self.mu) / len(x)
        ev, V = torch.linalg.eigh(cov)
        ev, V = ev.flip(0), V.flip(1)
        self.P, self.r = V[:, :r], r
        self.s = (((x - self.mu) @ self.P).pow(2).mean()).sqrt()
        self.variance = (ev[:r].sum() / ev.sum()).item()

    def down(self, x):
        return (center(x) - self.mu) @ self.P / self.s

    def up(self, z):
        return self.mu + self.s * z @ self.P.T


def features(Z):
    """Z: [..., n, r] -> [..., n, 4, r] holding z, m(Z), g(Z), tanh z."""
    n, r = Z.shape[-2:]
    count = torch.arange(1, n + 1, device=Z.device, dtype=Z.dtype)[:, None]
    m = Z.cumsum(-2) / count
    s = Z @ Z.transpose(-1, -2) / math.sqrt(r)
    s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device=Z.device).triu(1), float("-inf"))
    return torch.stack([Z, m, s.softmax(-1) @ Z, torch.tanh(Z)], -2)


def step(model, l, Z):
    return Z + model["b"][l] + torch.einsum("...fr,frs->...s", features(Z), model["W"][l])


def rollout(model, Z0):
    out = [Z0]
    for l in range(len(model["W"])):
        out.append(step(model, l, out[-1]))
    return torch.stack(out)


def errors(model, Z):
    """Relative errors as in the paper's Table 4. Z: [L+1, prompts, n, r]. model None = identity map."""
    if model is None:
        one, roll = Z[:-1], Z[:1].expand_as(Z)
    else:
        one, roll = torch.stack([step(model, l, Z[l]) for l in range(len(Z) - 1)]), rollout(model, Z[0])
    d = (one - Z[1:]).norm()
    return {"one_step": (d / Z[1:].norm()).item(), "increment": (d / (Z[1:] - Z[:-1]).norm()).item(),
            "rollout": ((roll[1:] - Z[1:]).norm() / Z[1:].norm()).item(),
            "final": ((roll[-1] - Z[-1]).norm() / Z[-1].norm()).item()}


def moments(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    return mx, X.std(0, unbiased=False).clamp(min=1e-8), my, Y.std(0, unbiased=False).clamp(min=1e-8)


def fit_layer(Z, dZ, ridge, threshold, iters=8):
    """Sequentially thresholded ridge regression of the increments. Z, dZ: [N, n, r]."""
    r = Z.shape[-1]
    X, Y = features(Z).reshape(-1, 4 * r), dZ.reshape(-1, r)
    mx, sx, my, sy = moments(X, Y)
    X, Y = (X - mx) / sx, (Y - my) / sy
    G = X.T @ X / len(X) + ridge * torch.eye(4 * r, device=X.device, dtype=X.dtype)
    R = X.T @ Y / len(X)
    coef = torch.linalg.solve(G, R)
    on = torch.ones_like(coef, dtype=torch.bool)
    for _ in range(iters if threshold else 0):
        new = on & (coef.abs() >= threshold)
        if torch.equal(new, on):
            break
        on = new
        keep = on.T.to(X.dtype)                                             # one masked system per output
        Gm = G * keep[:, :, None] * keep[:, None, :] + torch.diag_embed(1 - keep)
        coef = torch.linalg.solve(Gm, (R.T * keep)[..., None])[..., 0].T * on
    W = coef * sy / sx[:, None]
    return W.view(4, r, r), my - mx @ W


def fit(Z, ridge, threshold, extra=None):
    """Z: [L+1, prompts, n, r]; extra: more trajectories of the same shape."""
    if extra is not None:
        Z = torch.cat([Z, extra], 1)
    parts = [fit_layer(Z[l], Z[l + 1] - Z[l], ridge, threshold) for l in range(len(Z) - 1)]
    return {"W": torch.stack([p[0] for p in parts]), "b": torch.stack([p[1] for p in parts])}


def fit_select(Z, Zval, ridge, thresholds, extra=None):
    """The paper's rule: sparsest threshold whose validation rollout is within 2% of the best."""
    fits = [(t, fit(Z, ridge, t, extra)) for t in thresholds]
    errs = [errors(m, Zval)["rollout"] for _, m in fits]
    best = min(e for e in errs if e == e)
    t, m = max((f for f, e in zip(fits, errs) if e <= 1.02 * best), key=lambda f: f[0])
    return t, m


def zero_share(model):
    return (model["W"] == 0).double().mean().item()
