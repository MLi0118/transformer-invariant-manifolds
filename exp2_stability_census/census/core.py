"""Exact residual-stream dynamics of GPT-2 and GPT-Neo, and their derivatives at consensus.

Conventions follow the paper: a token is a ROW vector, a token state is [n, d],
a transverse perturbation of the first k tokens is H in R^{(k-1) x d}.

At a consensus state every token equals u, all attention averages are uniform
(positions enter these models only through the embedding), and one layer acts as

    H  ->  (H + S H B) D,      S = Q_k^T M_k Q_k                 (paper, C.5)

with B, D of size d x d depending on u and the layer.
"""
import math
import torch


def gelu_new(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_new_grad(x):
    c = math.sqrt(2 / math.pi)
    t = torch.tanh(c * (x + 0.044715 * x ** 3))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * c * (1 + 3 * 0.044715 * x ** 2)


def gelu(x):
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


def gelu_grad(x):
    return 0.5 * (1 + torch.erf(x / math.sqrt(2))) + x * torch.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)


ACT = {"gelu_new": (gelu_new, gelu_new_grad), "gelu": (gelu, gelu_grad)}


class Net:
    """Weights of a pre-LayerNorm GPT-2 / GPT-Neo model in one common form."""

    def __init__(self, model, device="cpu", dtype=torch.float64):
        cfg, sd = model.config, model.state_dict()
        t = lambda k: sd[k].detach().to(device=device, dtype=dtype)
        self.kind, self.device, self.dtype = cfg.model_type, device, dtype
        self.wte, self.wpe, self.layers = t("transformer.wte.weight"), t("transformer.wpe.weight"), []
        self.d, self.window = self.wte.shape[1], None
        if self.kind == "gpt2":
            self.L, self.heads, self.eps = cfg.n_layer, cfg.n_head, cfg.layer_norm_epsilon
            for l in range(self.L):
                p = f"transformer.h.{l}."
                WQ, WK, WV = t(p + "attn.c_attn.weight").split(self.d, 1)
                bq, bk, bv = t(p + "attn.c_attn.bias").split(self.d)
                scale = 1 / math.sqrt(self.d // self.heads) if cfg.scale_attn_weights else 1.0
                if cfg.scale_attn_by_inverse_layer_idx:
                    scale /= l + 1
                self.layers.append(dict(g1=t(p + "ln_1.weight"), c1=t(p + "ln_1.bias"), WQ=WQ, WK=WK, WV=WV,
                                        bq=bq, bk=bk, bv=bv, WO=t(p + "attn.c_proj.weight"), bo=t(p + "attn.c_proj.bias"),
                                        g2=t(p + "ln_2.weight"), c2=t(p + "ln_2.bias"), W1=t(p + "mlp.c_fc.weight"),
                                        b1=t(p + "mlp.c_fc.bias"), W2=t(p + "mlp.c_proj.weight"),
                                        b2=t(p + "mlp.c_proj.bias"), scale=scale))
        elif self.kind == "gpt_neo":
            self.L, self.heads, self.eps = cfg.num_layers, cfg.num_heads, cfg.layer_norm_epsilon
            self.window = cfg.window_size if "local" in cfg.attention_layers else None
            for l in range(self.L):
                p, a = f"transformer.h.{l}.", f"transformer.h.{l}.attn.attention."
                self.layers.append(dict(g1=t(p + "ln_1.weight"), c1=t(p + "ln_1.bias"), WQ=t(a + "q_proj.weight").T,
                                        WK=t(a + "k_proj.weight").T, WV=t(a + "v_proj.weight").T, bq=0.0, bk=0.0, bv=0.0,
                                        WO=t(a + "out_proj.weight").T, bo=t(a + "out_proj.bias"),
                                        g2=t(p + "ln_2.weight"), c2=t(p + "ln_2.bias"), W1=t(p + "mlp.c_fc.weight").T,
                                        b1=t(p + "mlp.c_fc.bias"), W2=t(p + "mlp.c_proj.weight").T,
                                        b2=t(p + "mlp.c_proj.bias"), scale=1.0))
        else:
            raise ValueError(f"{self.kind} is not supported: the formulas need sequential pre-LayerNorm blocks "
                             "with positions added only at the embedding (GPT-2 or GPT-Neo)")
        name = cfg.activation_function
        if name not in ACT:
            raise ValueError(f"activation {name} is not supported")
        self.act, self.act_grad = ACT[name]

    def embed(self, ids):
        ids = ids.to(self.device)
        return self.wte[ids] + self.wpe[: ids.shape[-1]]

    def norm(self, x, g, c):
        x = x - x.mean(-1, keepdim=True)
        return x / (x.pow(2).mean(-1, keepdim=True) + self.eps).sqrt() * g + c

    def attn(self, l, X, weights=False):
        p, (B, n, d) = self.layers[l], X.shape
        if self.window and n > self.window:
            raise ValueError(f"n = {n} exceeds the local attention window {self.window}")
        N = self.norm(X, p["g1"], p["c1"])
        cut = lambda y: y.view(B, n, self.heads, d // self.heads).transpose(1, 2)
        s = cut(N @ p["WQ"] + p["bq"]) @ cut(N @ p["WK"] + p["bk"]).transpose(-1, -2) * p["scale"]
        s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device=X.device).triu(1), float("-inf"))
        a = s.softmax(-1)
        y = (a @ cut(N @ p["WV"] + p["bv"])).transpose(1, 2).reshape(B, n, d) @ p["WO"] + p["bo"]
        return (y, a) if weights else y

    def mlp(self, l, X):
        p = self.layers[l]
        return self.act(self.norm(X, p["g2"], p["c2"]) @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]

    def block(self, l, X):
        X = X + self.attn(l, X)
        return X + self.mlp(l, X)

    def run(self, X, keep=True):
        """States after 0..L layers, [L+1, B, n, d] (or only the last)."""
        out = [X]
        for l in range(self.L):
            X = self.block(l, X)
            out.append(X)
        return torch.stack(out) if keep else X

    def _jnorm_times(self, x, g, W):
        """(derivative of the normalization at each row of x) @ W. x: [A, d]."""
        v = x - x.mean(-1, keepdim=True)
        s2 = v.pow(2).mean(-1) + self.eps                                  # [A]
        G = g[:, None] * W
        J = (G - G.mean(0, keepdim=True)).expand(len(x), *W.shape)
        return (J - v[:, :, None] * (v @ G)[:, None, :] / (self.d * s2)[:, None, None]) / s2.sqrt()[:, None, None]

    def consensus_derivatives(self, u):
        """u: [A, d] common rows. Returns the trajectory [L+1, A, d] and lists of
        B, D with shape [A, d, d] (one per layer)."""
        us, Bs, Ds, eye = [u], [], [], torch.eye(self.d, device=u.device, dtype=u.dtype)
        for l, p in enumerate(self.layers):
            Bs.append(self._jnorm_times(u, p["g1"], p["WV"] @ p["WO"]))
            mid = u + self.attn(l, u[:, None])[:, 0]
            h = self.norm(mid, p["g2"], p["c2"]) @ p["W1"] + p["b1"]
            Ds.append(eye + (self._jnorm_times(mid, p["g2"], p["W1"]) * self.act_grad(h)[:, None, :]) @ p["W2"])
            u = mid + self.mlp(l, mid[:, None])[:, 0]
            us.append(u)
        return torch.stack(us), Bs, Ds


def check_against_hf(net, model, ids):
    """Largest relative difference between our states and Hugging Face's."""
    model = model.to(net.device).to(net.dtype).eval()
    with torch.no_grad():
        hf = model.transformer(ids.to(net.device), output_hidden_states=True).hidden_states
        ours = net.run(net.embed(ids))
        last = net.norm(ours[-1], model.transformer.ln_f.weight, model.transformer.ln_f.bias)
    pairs = list(zip(ours[:-1], hf[:-1])) + [(last, hf[-1])]
    return max(((a - b).norm() / b.norm()).item() for a, b in pairs)


def transverse_basis(k, device="cpu", dtype=torch.float64):
    """Q_k: orthonormal basis of the vectors in R^k that sum to zero."""
    Q = torch.zeros(k, k - 1, device=device, dtype=dtype)
    for j in range(1, k):
        Q[:j, j - 1] = 1 / math.sqrt(j * (j + 1))
        Q[j, j - 1] = -j / math.sqrt(j * (j + 1))
    return Q


def averaging(k, device="cpu", dtype=torch.float64):
    """S = Q^T M Q with M_ij = 1/i for j <= i."""
    M = torch.ones(k, k, device=device, dtype=dtype).tril() / torch.arange(1, k + 1, device=device, dtype=dtype)[:, None]
    Q = transverse_basis(k, device, dtype)
    return Q.T @ M @ Q


def center(x):
    """Remove each token's feature mean (the neutral LayerNorm direction)."""
    return x - x.mean(-1, keepdim=True)


def top_singular(apply, adjoint, shape, device, dtype=torch.float64, steps=60, tol=1e-6, seed=0):
    """Largest singular value of A linear maps at once, by Lanczos on T*T with full
    reorthogonalization. shape = (A, p, q). Returns (values, relative residuals)."""
    g = torch.Generator(device=device).manual_seed(seed)
    A = shape[0]
    dot = lambda a, b: (a * b).flatten(1).sum(1)
    v = torch.randn(shape, generator=g, device=device, dtype=dtype)
    v = v / dot(v, v).sqrt()[:, None, None]
    V, al, be = [v], [], []
    steps = min(steps, shape[1] * shape[2])
    val = res = None
    for j in range(steps):
        z = adjoint(apply(V[-1]))
        al.append(dot(z, V[-1]))
        basis = torch.stack(V, 1).flatten(2)                               # [A, j+1, pq]
        z = z.flatten(1)
        for _ in range(2):
            z = z - torch.einsum("aj,ajx->ax", torch.einsum("ajx,ax->aj", basis, z), basis)
        b = z.norm(dim=1)
        T = torch.diag_embed(torch.stack(al, 1))
        if be:
            o = torch.diag_embed(torch.stack(be, 1), 1)
            T = T + o + o.transpose(1, 2)
        ev, U = torch.linalg.eigh(T)
        val, res = ev[:, -1].clamp(min=0), (b * U[:, -1, -1].abs()) / ev[:, -1].clamp(min=1e-300)
        if res.max() < tol or b.max() < 1e-14:
            break
        be.append(b)
        V.append((z / b.clamp(min=1e-300)[:, None]).view(shape))
    return val.sqrt(), res
