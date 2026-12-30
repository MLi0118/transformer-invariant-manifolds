"""Fit least squares and measure the prediction error |fhat - f*|_n^2.

The proof uses only one fact about fhat: its training loss is at most that of
f*. So a fit need not be a global minimum for the bound to cover it, but it
must beat the truth on the training data. We record that as `beats_truth`.
"""
import torch
from .optim import BatchedAdam, cosine
from .radius import _perturb


def fit(model, x, teacher, fstar, w, sigma, near, steps, lr, gen, eval_every=50):
    """w: [B, n], sigma: [B], near: [B] bool. Returns dict of [B] tensors at the
    lowest training loss seen."""
    B = w.shape[0]
    y = fstar + sigma[:, None] * w
    far = model.init(B, gen, x.device)
    close = _perturb(teacher, B, 0.02, gen)
    start = {k: torch.where(near.view(-1, *[1] * (far[k].dim() - 1)), close[k], far[k]) for k in far}
    opt = BatchedAdam(start, lr)
    best = torch.full((B,), float("inf"), device=x.device)
    err = torch.full_like(best, float("nan"))

    def look():
        with torch.no_grad():
            f = model.forward(opt.p, x)
            loss, e = (y - f).pow(2).mean(1), (f - fstar).pow(2).mean(1)
            better = loss < best
            best[better], err[better] = loss[better], e[better]

    for s in range(steps):
        if s % eval_every == 0:
            look()
        opt.step((y - model.forward(opt.p, x)).pow(2).mean(1), cosine(s, steps))
    look()
    truth = (sigma[:, None] * w).pow(2).mean(1)
    return {"train_loss": best, "truth_loss": truth, "error": err, "beats_truth": best <= truth * (1 + 1e-6)}


def fit_all(model, x, teacher, fstar, noise, sigmas, restarts, steps, lr, gen, chunk):
    """Per (noise draw, sigma): run `restarts` fits, keep the lowest training loss."""
    jobs = [(i, s, r) for s in sigmas for i in range(noise.shape[0]) for r in range(restarts)]
    rows, pos = {}, 0
    while pos < len(jobs):
        part = jobs[pos:pos + chunk]
        out_of_memory = False
        try:
            out = fit(model, x, teacher, fstar, noise[[j[0] for j in part]],
                      torch.tensor([j[1] for j in part], device=x.device, dtype=x.dtype),
                      torch.tensor([j[2] % 2 == 1 for j in part], device=x.device), steps, lr, gen)
        except torch.cuda.OutOfMemoryError:
            if chunk == 1:
                raise
            out_of_memory = True
        if out_of_memory:                    # outside `except`, so the failed tensors are freed
            torch.cuda.empty_cache()
            chunk = max(1, min(chunk, len(part)) // 2)
            print(f"  out of memory: retrying with {chunk} copies at once", flush=True)
            continue
        out = {k: v.cpu().tolist() for k, v in out.items()}
        for row, (i, s, r) in enumerate(part):
            rec = {k: v[row] for k, v in out.items()} | {"draw": i, "sigma": s, "restart": r}
            if (i, s) not in rows or rec["train_loss"] < rows[i, s]["train_loss"]:
                rows[i, s] = rec
        pos += len(part)
    return list(rows.values())
