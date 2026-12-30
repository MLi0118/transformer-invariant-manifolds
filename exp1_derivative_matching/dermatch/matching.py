"""Fits that use the true derivatives."""
import torch
from .core import averaging                                                  # noqa: F401
from .optim import cosine
from .reduced import features, moments, rollout, step, zero_share            # noqa: F401
from .transverse import compose, frobenius_root, frobenius_sq, model_transverse


def shared_layerwise(PA, PK, traj):
    """Closed form: one set of coefficients that best matches the projected layer
    derivatives at all training anchors (least squares). PA, PK: [A, L, r, r]."""
    A, L, r, _ = PA.shape
    W = torch.zeros(L, 4, r, r, device=PA.device, dtype=PA.dtype)
    b = torch.zeros(L, r, device=PA.device, dtype=PA.dtype)
    eye = torch.eye(r, device=PA.device, dtype=PA.dtype)
    for l in range(L):
        u = traj[:, l]
        tau = 1 - torch.tanh(u) ** 2                                         # [A, r], one regressor per input row
        X = torch.stack([torch.ones_like(tau), tau], -1).transpose(0, 1)     # [r, A, 2]
        Y = (PA[:, l] - eye).transpose(0, 1)                                 # [r, A, r]
        G = X.mT @ X / A + 1e-6 * torch.eye(2, device=X.device, dtype=X.dtype)
        sol = torch.linalg.solve(G, X.mT @ Y / A)                            # [r, 2, r]
        W[l, 0], W[l, 3], W[l, 1] = sol[:, 0], sol[:, 1], PK[:, l].mean(0)
        b[l] = (traj[:, l + 1] - u - u @ (W[l, 0] + W[l, 1]) - torch.tanh(u) @ W[l, 3]).mean(0)
    return {"W": W, "b": b}


def train(start, Z, u0, C, k, lam, cfg, seed, trajectory=True, dtype=torch.float32):
    """Minimise  trajectory loss + lam * derivative loss  from `start`.

    trajectory loss: relative squared increment error averaged over layers, plus the
                     relative squared error of the full rollout
    derivative loss: squared Frobenius error of the whole-stack transverse derivative,
                     relative to the true one, averaged over training anchors
    """
    Z, u0, C = Z.to(dtype), u0.to(dtype), C.to(dtype)
    L = len(Z) - 1
    # optimise standardized coefficients and a centered intercept, as in the regression: entries get a comparable
    # scale, and zeroing a coefficient does not shift the prediction by that feature's mean
    r, sc, mean = Z.shape[-1], [], []
    for l in range(L):
        mx, sx, _, sy = moments(features(Z[l]).reshape(-1, 4 * Z.shape[-1]), (Z[l + 1] - Z[l]).reshape(-1, Z.shape[-1]))
        sc.append((sy / sx[:, None]).view(4, r, r)); mean.append(mx.view(4, r))
    sc, mean = torch.stack(sc), torch.stack(mean)
    shift = lambda W: torch.einsum("lfr,lfrs->ls", mean, W)
    th = (start["W"].to(dtype) / sc).requires_grad_(True)
    beta = (start["b"].to(dtype) + shift(start["W"].to(dtype))).requires_grad_(True)

    def current():
        W = th * mask * sc
        return {"W": W, "b": beta - shift(W)}

    mask = torch.ones_like(th)
    R = frobenius_root(k, L, Z.device, dtype)
    size = frobenius_sq(C, R)
    inc = Z[1:] - Z[:-1]
    opt = torch.optim.Adam([th, beta], lr=cfg["lr"])
    g, log = torch.Generator().manual_seed(seed), []
    for s in range(cfg["steps"]):
        # raise the threshold gradually over the middle of training, so the other coefficients can adapt
        if cfg.get("threshold") and s % 10 == 0:
            ramp = min(1.0, max(0.0, (s / cfg["steps"] - 0.2) / 0.5))
            mask = mask * (th.detach().abs() >= ramp * cfg["threshold"]).to(dtype)
        for group in opt.param_groups:
            group["lr"] = cfg["lr"] * cosine(s, cfg["steps"])
        m = current()
        loss = 0.0
        if trajectory:
            one = torch.stack([step(m, l, Z[l]) - Z[l] for l in range(L)])
            loss = ((one - inc).pow(2).flatten(1).sum(1) / inc.pow(2).flatten(1).sum(1)).mean()
            loss = loss + (rollout(m, Z[0])[1:] - Z[1:]).pow(2).sum() / Z[1:].pow(2).sum()
        if lam:
            i = torch.randperm(len(u0), generator=g)[: cfg["batch_anchors"]].to(Z.device)
            loss = loss + lam * (frobenius_sq(model_transverse(m, u0[i]) - C[i], R) / size[i]).mean()
        log.append(loss.item() if s % 50 == 0 or s == cfg["steps"] - 1 else None)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([th, beta], 1.0)
        opt.step()
    m = current()
    return {"W": m["W"].detach().double(), "b": m["b"].detach().double(), "loss": [v for v in log if v is not None]}


def single_anchor(PA, PK, C, k, cfg):
    """Free A_l, K_l for each anchor separately, started at the layerwise projection.
    Not a usable model: it shows whether the r-dimensional form itself is the obstacle."""
    dt = torch.float64
    A = [PA[:, l].clone().requires_grad_(True) for l in range(PA.shape[1])]
    K = [PK[:, l].clone().requires_grad_(True) for l in range(PA.shape[1])]
    R = frobenius_root(k, PA.shape[1], PA.device, dt)
    size, opt = frobenius_sq(C, R), torch.optim.Adam(A + K, lr=cfg["lr"])
    best, keep = torch.full((len(C),), float("inf"), device=C.device, dtype=dt), C.clone()
    for s in range(cfg["steps"] + 1):
        for group in opt.param_groups:
            group["lr"] = cfg["lr"] * cosine(s, cfg["steps"])
        Ch = compose(A, K)
        e = frobenius_sq(Ch - C, R) / size
        with torch.no_grad():
            better = e < best
            best[better], keep[better] = e[better], Ch[better]
        opt.zero_grad(); e.sum().backward(); opt.step()
    return keep.detach()
