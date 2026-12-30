"""Adam over B independent copies, with per-copy gradient clipping."""
import math
import torch


def cosine(step, steps, warm=0.05):
    w = max(1, int(warm * steps))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, steps - w)))


class BatchedAdam:
    def __init__(self, params, lr, clip=1.0, b1=0.9, b2=0.999, eps=1e-8):
        self.p = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        self.m = {k: torch.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: torch.zeros_like(v) for k, v in self.p.items()}
        self.lr, self.clip, self.b1, self.b2, self.eps, self.t = lr, clip, b1, b2, eps, 0

    def step(self, loss_per_copy, lr_scale=1.0):
        """loss_per_copy: [B], minimised. Copies do not interact."""
        keys = list(self.p)
        grads = torch.autograd.grad(loss_per_copy.sum(), [self.p[k] for k in keys])
        with torch.no_grad():
            sq = sum(g.flatten(1).pow(2).sum(1) for g in grads)
            coef = (self.clip / (sq.sqrt() + 1e-12)).clamp(max=1.0)
            coef = torch.nan_to_num(coef, nan=0.0)
            self.t += 1
            c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
            for k, g in zip(keys, grads):
                g = torch.nan_to_num(g) * coef.view(-1, *[1] * (g.dim() - 1))
                self.m[k].mul_(self.b1).add_(g, alpha=1 - self.b1)
                self.v[k].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                self.p[k].sub_(self.lr * lr_scale * (self.m[k] / c1) / ((self.v[k] / c2).sqrt() + self.eps))
