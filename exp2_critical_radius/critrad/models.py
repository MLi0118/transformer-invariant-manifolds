"""Batched function classes.

Every model trains B independent copies at once. Parameters are a dict of
tensors with a leading copy dimension B; the design points x are shared.
`forward(params, x)` returns predictions of shape [B, n].
Because the copies never interact, d(sum of losses)/d(params) gives each copy
its own gradient, and elementwise Adam trains them independently.
"""
import math
import torch


class Linear:
    """f(x) = <theta, x>. The control: its complexity has a closed form."""
    name = "linear"

    def __init__(self, d_in, width=None, **_):
        self.d_in = d_in

    def init(self, B, gen, device):
        return {"w": torch.randn(B, self.d_in, generator=gen, device=device) / math.sqrt(self.d_in)}

    def forward(self, p, x):
        return p["w"] @ x.T

    out_keys = ("w",)


class MLP:
    """Two hidden layers, GELU."""
    name = "mlp"

    def __init__(self, d_in, width, **_):
        self.d_in, self.m = d_in, width

    def init(self, B, gen, device):
        r = lambda *s: torch.randn(*s, generator=gen, device=device)
        d, m = self.d_in, self.m
        return {
            "w1": r(B, d, m) / math.sqrt(d), "b1": r(B, 1, m),
            "w2": r(B, m, m) / math.sqrt(m), "b2": r(B, 1, m),
            "w3": r(B, m, 1) / math.sqrt(m), "b3": torch.zeros(B, 1, 1, device=device),
        }

    def forward(self, p, x):
        g = torch.nn.functional.gelu
        h = g(torch.matmul(x, p["w1"]) + p["b1"])
        h = g(torch.bmm(h, p["w2"]) + p["b2"])
        return (torch.bmm(h, p["w3"]) + p["b3"]).squeeze(-1)

    out_keys = ("w3", "b3")


def _rms_norm(h):
    return h / (h.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


class Transformer:
    """One pre-norm block (self-attention + MLP), mean pooling, scalar output.

    The d_in coordinates are read as `tokens` tokens of d_in/tokens features.
    """
    name = "transformer"

    def __init__(self, d_in, width, tokens=4, heads=4, **_):
        if d_in % tokens or width % heads:
            raise ValueError("d_in must divide by tokens and width by heads")
        self.d_in, self.m, self.T, self.H = d_in, width, tokens, heads
        self.p = d_in // tokens

    def init(self, B, gen, device):
        r = lambda *s: torch.randn(*s, generator=gen, device=device)
        m, s = self.m, 1 / math.sqrt(self.m)
        return {
            "emb": r(B, self.p, m) / math.sqrt(self.p), "pos": r(B, 1, self.T, m) * 0.5,
            "q": r(B, m, m) * s, "k": r(B, m, m) * s, "v": r(B, m, m) * s, "o": r(B, m, m) * s,
            "f1": r(B, m, 2 * m) * s, "c1": r(B, 1, 1, 2 * m),
            "f2": r(B, 2 * m, m) / math.sqrt(2 * m),
            "out": r(B, m, 1) * s, "bias": torch.zeros(B, 1, device=device),
        }

    def forward(self, p, x):
        n, T, H, m = x.shape[0], self.T, self.H, self.m
        lin = lambda h, w: torch.einsum("bntd,bde->bnte", h, w)
        h = torch.einsum("ntp,bpm->bntm", x.view(n, T, self.p), p["emb"]) + p["pos"]
        B = h.shape[0]
        z = _rms_norm(h)
        q, k, v = (lin(z, p[c]).view(B, n, T, H, m // H).transpose(2, 3) for c in "qkv")
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(m // H), dim=-1)
        h = h + lin((a @ v).transpose(2, 3).reshape(B, n, T, m), p["o"])
        z = _rms_norm(h)
        h = h + lin(torch.nn.functional.gelu(lin(z, p["f1"]) + p["c1"]), p["f2"])
        pooled = _rms_norm(h).mean(2)
        return torch.bmm(pooled, p["out"]).squeeze(-1) + p["bias"]

    out_keys = ("out", "bias")


MODELS = {c.name: c for c in (Linear, MLP, Transformer)}


def n_params(model):
    g = torch.Generator().manual_seed(0)
    return sum(v[0].numel() for v in model.init(1, g, "cpu").values())


def make_teacher(model, x, gen, target_norm=1.0):
    """One random network from the class, rescaled so its empirical norm is
    target_norm. Only output weights are rescaled, so it stays in the class
    (the model is well specified, as the theory assumes)."""
    p = model.init(1, gen, x.device)
    with torch.no_grad():
        scale = target_norm / model.forward(p, x).pow(2).mean().sqrt()
        for k in model.out_keys:
            p[k] = p[k] * scale
        return p, model.forward(p, x)[0]
