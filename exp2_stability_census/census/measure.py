"""The three measurements. Everything is in float64 on the centered residual stream."""
import math
import torch
from .core import averaging, center, top_singular, transverse_basis


# ---------- 1. stability at consensus ----------

def apply_stack(Bs, Ds, S, H):
    """Transverse derivative of the full stack: H -> (H + S H B) D, layer by layer."""
    for B, D in zip(Bs, Ds):
        H = (H + S @ H @ B) @ D
    return H


def adjoint_stack(Bs, Ds, S, Y):
    for B, D in zip(reversed(Bs), reversed(Ds)):
        Y = Y @ D.mT
        Y = Y + S.T @ Y @ B.mT
    return Y


def pca(net, ids, r):
    x = center(net.run(net.embed(ids))).reshape(-1, net.d)
    mu = x.mean(0)
    ev, V = torch.linalg.eigh((x - mu).T @ (x - mu) / len(x))
    return mu, V.flip(1)[:, :r], (ev.flip(0)[:r].sum() / ev.sum()).item()


def pick_anchor_tokens(net, ids, count, seed):
    """Layer-0 states of real tokens, all with different (token, position)."""
    g = torch.Generator().manual_seed(seed)
    out, seen = [], set()
    for j in torch.randperm(ids.numel(), generator=g).tolist():
        p, i = divmod(j, ids.shape[1])
        if (int(ids[p, i]), i) not in seen:
            seen.add((int(ids[p, i]), i)); out.append((p, i))
        if len(out) == count:
            break
    X = net.embed(ids)
    return torch.stack([X[p, i] for p, i in out])


def stability(net, u0, lengths, mu, P, chunk, steps, seed=0):
    """For each anchor and length n:
      q_full   largest stretch of a transverse perturbation, in the centered space
      typical  root-mean-square stretch of a random transverse perturbation
      q_pca    the paper's q^P: anchor lifted from r PCA coordinates, projection only at the two ends
    growth = |pi u_L| / |pi u_0|. Dividing a stretch by it gives the RELATIVE stretch: disagreement
    compared with token size, which is what the next normalization sees."""
    out = {"growth": [], "residual": 0.0, **{f"{k}_{n}": [] for k in ("q_full", "typical", "q_pca") for n in lengths}}
    g = torch.Generator(device=u0.device).manual_seed(seed)
    for u in u0.split(chunk):
        us, B, D = net.consensus_derivatives(u)
        size = center(us).norm(dim=-1)
        out["growth"] += (size[-1] / size[0]).tolist()
        _, Bp, Dp = net.consensus_derivatives(mu + (center(u) - mu) @ P @ P.T)
        for n in lengths:
            S = averaging(n, u.device, u.dtype)
            v, r = top_singular(lambda H: center(apply_stack(B, D, S, center(H))),
                                lambda Y: center(adjoint_stack(B, D, S, center(Y))),
                                (len(u), n - 1, net.d), u.device, u.dtype, steps=steps, seed=seed)
            out[f"q_full_{n}"] += v.tolist()
            vp, rp = top_singular(lambda H: apply_stack(Bp, Dp, S, H @ P.T) @ P,
                                  lambda Y: adjoint_stack(Bp, Dp, S, Y @ P.T) @ P,
                                  (len(u), n - 1, P.shape[1]), u.device, u.dtype, steps=steps, seed=seed)
            out[f"q_pca_{n}"] += vp.tolist()
            out["residual"] = max(out["residual"], r.max().item(), rp.max().item())
            sq = 0
            for _ in range(8):
                H = center(torch.randn(len(u), n - 1, net.d, generator=g, device=u.device, dtype=u.dtype))
                sq = sq + center(apply_stack(B, D, S, H)).pow(2).flatten(1).sum(1) / H.pow(2).flatten(1).sum(1) / 8
            out[f"typical_{n}"] += sq.sqrt().tolist()
    return out


# ---------- 2. from consensus to a real prompt ----------

def path(net, ids, points, tol, chunk):
    """X_t = xbar + t (X - xbar): t = 0 is the nearest consensus state, t = 1 the real prompt.
    Compares the linear prediction made at xbar with the true disagreement after L layers."""
    n = ids.shape[1]
    ts = torch.logspace(-3, 0, points, dtype=net.dtype, device=net.device)
    Q, S = transverse_basis(n, net.device, net.dtype), averaging(n, net.device, net.dtype)
    err, gain, rel, pred = [], [], [], []
    for X in net.embed(ids).split(max(1, chunk // 2)):
        bar = X.mean(1, keepdim=True)
        H = Q.T @ X
        _, B, D = net.consensus_derivatives(bar[:, 0])
        lin = center(apply_stack(B, D, S, H))
        h, ln = center(H).flatten(1).norm(dim=1), lin.flatten(1).norm(dim=1)
        pred.append(ln / h)
        e, gn, rl = [], [], []
        for t in ts:
            X0 = bar + t * (X - bar)
            Y = net.run(X0, keep=False)
            true = center(Q.T @ Y) / t
            e.append((true - lin).flatten(1).norm(dim=1) / ln)
            gn.append(true.flatten(1).norm(dim=1) / h)
            rl.append(relative_distance(Y) / relative_distance(X0))
        err.append(torch.stack(e, 1)); gain.append(torch.stack(gn, 1)); rel.append(torch.stack(rl, 1))
    err = torch.cat(err)
    reach = []
    for row in err.tolist():                                                # largest t with error below tol all the way
        ok = 0
        while ok < points and row[ok] < tol:
            ok += 1
        if ok in (0, points):
            reach.append(float(ts[0]) if ok == 0 else 1.0)
        else:
            a, b = math.log(max(row[ok - 1], 1e-15)), math.log(row[ok])
            w = (math.log(tol) - a) / (b - a)
            reach.append(math.exp((1 - w) * math.log(ts[ok - 1]) + w * math.log(ts[ok])))
    return {"t": ts.tolist(), "error": err.tolist(), "gain": torch.cat(gain).tolist(), "relative_change": torch.cat(rel).tolist(),
            "predicted_gain": torch.cat(pred).tolist(), "reach": reach}


def relative_distance(X):
    """rho = dist(pi X, consensus) / |pi X| for each prompt."""
    X = center(X)
    return (X - X.mean(-2, keepdim=True)).flatten(-2).norm(dim=-1) / X.flatten(-2).norm(dim=-1)


# ---------- 3. the hypotheses of Theorem 6 ----------

def layer_bounds(net):
    """phi_l = sqrt(d) Lip(MLP_l) and |A_l^h| for every head, with LayerNorm gains absorbed as in the paper."""
    x = torch.linspace(-10, 10, 200001, dtype=net.dtype, device=net.device)
    lip_act = net.act_grad(x).abs().max().item()
    s2 = lambda M: torch.linalg.matrix_norm(M, 2)
    dh, phi, anorm = net.d // net.heads, [], []
    for p in net.layers:
        phi.append(math.sqrt(net.d) * s2(p["g2"][:, None] * p["W1"]).item() * lip_act * s2(p["W2"]).item())
        anorm.append(torch.stack([s2((p["g1"][:, None] * p["WV"][:, h * dh:(h + 1) * dh]) @ p["WO"][h * dh:(h + 1) * dh])
                                  for h in range(net.heads)]))
    return phi, anorm


def theorem6(net, ids, chunk):
    """R_l is the largest non-decreasing sequence allowed by (H1). For each layer:
      lam_bound  the smallest lambda permitted by (H2), from operator norms (infinite if R does not grow)
      lam_seen   the smallest lambda consistent with what the tokens actually did in that layer
    Token 1 is the reference in the theorem. 'skip_first' repeats everything with token 2 as the reference and
    token 1 left out; that version is descriptive only, the theorem does not cover it."""
    rt, (phi, anorm) = math.sqrt(net.d), layer_bounds(net)
    acc = {k: {"omega_ratio": [], "rho_ratio": [], "layers_growing": [], "layers_shrinking": [], "lam_bound": [], "lam_seen": []}
           for k in ("from_first", "skip_first")}
    outlier, rho_curve = [], []
    for X in net.embed(ids).split(chunk):
        states, mids, alphas = [X], [], []
        for l in range(net.L):
            y, a = net.attn(l, states[-1], weights=True)
            mids.append(states[-1] + y)
            alphas.append(rt * torch.einsum("bhij,h->bij", a, anorm[l]))
            states.append(mids[-1] + net.mlp(l, mids[-1]))
        st, md = center(torch.stack(states)), center(torch.stack(mids))     # [L+1, B, n, d], [L, B, n, d]
        size = st.norm(dim=-1)
        outlier += (size[..., 0] / size[..., 1:].median(-1).values).amax(0).tolist()
        rho_curve.append(torch.stack([relative_distance(s) for s in st], 1))
        for name, f in (("from_first", 0), ("skip_first", 1)):
            m = size[..., f:].amin(-1)
            m = torch.cat([torch.minimum(m[:-1], md.norm(dim=-1)[..., f:].amin(-1)), m[-1:]])
            R = m.flip(0).cummin(0).values.flip(0)                           # [L+1, B]
            xi = (st[:, :, f + 1:] - st[:, :, f:f + 1]).norm(dim=-1)         # [L+1, B, n-1-f]
            om = xi.amax(-1) / R
            dR, o = R[1:] - R[:-1], acc[name]
            grows = dR > 1e-9 * R[:-1]
            o["omega_ratio"] += (om[-1] / om[0]).tolist()
            o["rho_ratio"] += (relative_distance(st[-1][:, f:]) / relative_distance(st[0][:, f:])).tolist()
            o["layers_growing"] += grows.double().mean(0).tolist()
            o["layers_shrinking"] += (om[1:] < om[:-1]).double().mean(0).tolist()
            inf = torch.full_like(dR, float("inf"))
            bound, seen = [], []
            for l in range(net.L):
                aii = alphas[l].diagonal(dim1=1, dim2=2)[:, f + 1:]
                lam = (phi[l] + aii + phi[l] * aii / R[l][:, None]).amax(-1)
                act = ((xi[l + 1] - xi[l]) * R[l][:, None] / xi[l].clamp(min=1e-300)).amax(-1)
                bound.append(torch.where(grows[l], lam / dR[l], inf[l])); seen.append(torch.where(grows[l], act / dR[l], inf[l]))
            o["lam_bound"].append(torch.stack(bound, 1)); o["lam_seen"].append(torch.stack(seen, 1))
    for o in acc.values():
        for k in ("lam_bound", "lam_seen"):
            v = torch.cat(o[k])
            fin = v[torch.isfinite(v)]
            o[k] = {"share_below_1": (v < 1).double().mean().item(), "median_where_growing": fin.median().item() if len(fin) else None,
                    "min": fin.min().item() if len(fin) else None}
    return acc | {"first_token_outlier": outlier, "rho_curve": torch.cat(rho_curve).mean(0).tolist()}
