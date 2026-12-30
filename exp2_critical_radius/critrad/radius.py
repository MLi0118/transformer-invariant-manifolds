"""Estimate the localized Gaussian complexity and the critical radius.

Notation: g = f - f*, |g|_n the empirical norm, Z_g = (1/n) sum_i w_i g(x_i).

Neural classes are not star-shaped, which the theory needs, so we work with the
star hull {a*g : a in [0,1]}. It contains F - f*, so its radius is the one the
master bound applies to. The best multiple of g inside the ball of radius
delta is a = min(1, delta/|g|_n), hence

    sup over the localized star hull = sup_f  Z_g * min(1, delta/|g|_n).

That is an unconstrained problem in the network weights. Every network visited
during ascent is a candidate at EVERY delta, so we store its pair (Z, |g|_n)
and pool. The pooled estimate is a lower bound on the true supremum,
non-increasing after division by delta, and defined for all delta, so the
critical inequality is solved by bisection with no interpolation.
"""
import torch
from .optim import BatchedAdam, cosine


def _perturb(teacher, B, rel, gen):
    out = {}
    for k, v in teacher.items():
        v = v.expand(B, *v.shape[1:])
        noise = torch.randn(v.shape, generator=gen, device=v.device)
        out[k] = v + rel * noise * v.pow(2).flatten(1).mean(1).sqrt().view(-1, *[1] * (v.dim() - 1)).clamp(min=1e-3)
    return out


def ascend(model, x, teacher, fstar, w, deltas, near, steps, lr, gen, record=60):
    """One ascent run per row. w: [B, n] signed noise; deltas: [B];
    near: [B] bool, start next to the teacher (else a fresh random network).
    Returns Z and |g|_n of recorded iterates, each [B, R]."""
    B, n = w.shape
    far = model.init(B, gen, x.device)
    close = _perturb(teacher, B, 0.02, gen)
    start = {k: torch.where(near.view(-1, *[1] * (far[k].dim() - 1)), close[k], far[k]) for k in far}
    opt = BatchedAdam(start, lr)
    keep = set(int(i) for i in torch.linspace(0, steps - 1, min(record, steps)).round())
    Zs, Ns = [], []

    def zn():
        g = model.forward(opt.p, x) - fstar
        return (w * g).mean(1), (g.pow(2).mean(1) + 1e-12).sqrt()

    for s in range(steps):
        Z, N = zn()
        if s in keep:
            Zs.append(Z.detach()); Ns.append(N.detach())
        # dividing by delta puts all radii on one scale
        opt.step(-Z * torch.clamp(deltas / N, max=1.0) / deltas, cosine(s, steps))
    with torch.no_grad():
        Z, N = zn()
        Zs.append(Z); Ns.append(N)
    return torch.stack(Zs, 1), torch.stack(Ns, 1)


class Pool:
    """Candidates (Z, |g|_n) for each noise draw and sign."""

    def __init__(self, Z, N):
        """Z, N: [draws, 2 signs, candidates], float64 cpu."""
        ok = torch.isfinite(Z) & torch.isfinite(N)
        self.Z = torch.where(ok, Z, torch.zeros_like(Z)).double()
        self.N = torch.where(ok, N, torch.ones_like(N)).double()

    def _reduce(self, vals, two_sided):
        best = vals.amax(-1).clamp(min=0.0)            # g = 0 is always allowed
        per_draw = best.amax(1) if two_sided else best.mean(1)
        return per_draw

    def star(self, delta, two_sided=True):
        """Per-draw supremum over the localized star hull."""
        return self._reduce(self.Z * torch.clamp(delta / self.N, max=1.0), two_sided)

    def critical_radius(self, sigma, two_sided=True, idx=None, lo=1e-6, hi=1e3):
        """Smallest delta with G(delta) <= delta^2/(2 sigma)."""
        def slack(d):
            v = self.star(d, two_sided)
            v = v if idx is None else v[idx]
            return float(v.mean()) / d - d / (2 * sigma)   # strictly decreasing in d
        if slack(lo) <= 0:
            return lo
        for _ in range(80):
            mid = (lo * hi) ** 0.5
            lo, hi = (mid, hi) if slack(mid) > 0 else (lo, mid)
        return hi


def estimate_pool(model, x, teacher, fstar, noise, delta_grid, restarts, steps, lr, gen, chunk):
    """noise: [draws, n]. Runs draws * 2 signs * len(delta_grid) * restarts ascents.
    Returns the full pool, the pool from the first 75% of steps, and the chunk size used."""
    D, dev = noise.shape[0], x.device
    jobs = [(i, s, d, r) for d in delta_grid for r in range(restarts) for i in range(D) for s in (0, 1)]
    cells = [[([], []) for _ in range(2)] for _ in range(D)]
    pos = 0
    while pos < len(jobs):
        part = jobs[pos:pos + chunk]
        out_of_memory = False
        try:
            w = torch.stack([noise[i] * (1 if s == 0 else -1) for i, s, _, _ in part])
            Z, N = ascend(model, x, teacher, fstar, w,
                          torch.tensor([j[2] for j in part], device=dev, dtype=x.dtype),
                          torch.tensor([j[3] % 2 == 0 for j in part], device=dev),
                          steps, lr, gen)
        except torch.cuda.OutOfMemoryError:
            if chunk == 1:
                raise
            out_of_memory = True
        if out_of_memory:                    # outside `except`, so the failed tensors are freed
            torch.cuda.empty_cache()
            chunk = max(1, min(chunk, len(part)) // 2)
            print(f"  out of memory: retrying with {chunk} copies at once", flush=True)
            continue
        Z, N = Z.double().cpu(), N.double().cpu()
        for row, (i, s, _, _) in enumerate(part):
            cells[i][s][0].append(Z[row]); cells[i][s][1].append(N[row])
        pos += len(part)
    # [draws, 2, runs, recorded iterates]
    Z = torch.stack([torch.stack([torch.stack(cells[i][s][0]) for s in (0, 1)]) for i in range(D)])
    N = torch.stack([torch.stack([torch.stack(cells[i][s][1]) for s in (0, 1)]) for i in range(D)])
    early = 3 * Z.shape[-1] // 4        # for the convergence check
    return Pool(Z.flatten(2), N.flatten(2)), Pool(Z[..., :early].flatten(2), N[..., :early].flatten(2)), chunk
