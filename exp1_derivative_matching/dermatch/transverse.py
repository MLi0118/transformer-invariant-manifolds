"""Transverse derivatives as matrix polynomials.

Layers act on H as H -> H A_l + S H K_l. Powers of S pass through, so a whole
stack is H -> sum_j S^j H C_j with j = 0..L and C_j of size r x r. The true stack
projected at both ends has the same form (A = D, K = B D at full width, then
C_j -> P^T C_j P), so the two are compared coefficient by coefficient, without
any approximation. Coefficients have shape [anchors, L+1, r, r].
"""
import torch
from .core import averaging, top_singular


def compose(As, Ks, left=None, right=None):
    """As, Ks: lists of [A, d, d]. Optional projections at the start (r x d) and end (d x r)."""
    A, d = As[0].shape[0], As[0].shape[1]
    C0 = (torch.eye(d, device=As[0].device, dtype=As[0].dtype) if left is None else left).expand(A, -1, -1)
    C = [C0]
    for Al, Kl in zip(As, Ks):
        new = [c @ Al for c in C] + [torch.zeros_like(C0)]
        for j, c in enumerate(C):
            new[j + 1] = new[j + 1] + c @ Kl
        C = new
    C = torch.stack(C, 1)
    return C if right is None else C @ right


def true_transverse(net, red, u0, chunk=16):
    """Returns the projected true coefficients, the layerwise projections (A, K) and
    the reduced consensus trajectory for anchors with full-width common row u0 [A, d]."""
    out, PA, PK, traj = [], [], [], []
    P = red.P
    for u in u0.split(chunk):
        us, B, D = net.consensus_derivatives(u)
        BD = [b @ d for b, d in zip(B, D)]
        out.append(compose(D, BD, P.T, P))
        PA.append(torch.stack([P.T @ d @ P for d in D], 1)); PK.append(torch.stack([P.T @ k @ P for k in BD], 1))
        traj.append(red.down(us).transpose(0, 1))
    return torch.cat(out), torch.cat(PA), torch.cat(PK), torch.cat(traj)


def model_matrices(model, u0):
    """A_l, K_l of the fitted model along its own consensus trajectory (10)-(11)."""
    u, As, Ks, (L, _, r, _) = u0, [], [], model["W"].shape
    eye = torch.eye(r, device=u0.device, dtype=u0.dtype)
    for l in range(L):
        W1, W2, W3, W4 = model["W"][l]
        th = torch.tanh(u)
        As.append(eye + W1 + (1 - th ** 2)[:, :, None] * W4)
        Ks.append((W2 + W3).expand(len(u), r, r))
        u = u + model["b"][l] + u @ (W1 + W2 + W3) + th @ W4
    return As, Ks


def model_transverse(model, u0):
    return compose(*model_matrices(model, u0))


def norms(C, k, steps=60):
    """Operator norm of H -> sum_j S^j H C_j on (k-1) x r matrices, one per anchor."""
    S = averaging(k, C.device, C.dtype)

    def apply(H):
        Y = H @ C[:, -1]
        for j in range(C.shape[1] - 2, -1, -1):
            Y = S @ Y + H @ C[:, j]
        return Y

    def adjoint(Y):
        out, T = 0, Y
        for j in range(C.shape[1]):
            out = out + T @ C[:, j].transpose(-1, -2)
            T = S.T @ T
        return out

    val, res = top_singular(apply, adjoint, (len(C), k - 1, C.shape[-1]), C.device, C.dtype, steps=steps)
    return val


def frobenius_root(k, L, device, dtype):
    """R with ||H -> sum S^j H C_j||_F^2 = ||sum_j R_ij C_j||^2."""
    S, pw = averaging(k), [torch.eye(k - 1, dtype=torch.float64)]
    for _ in range(L):
        pw.append(S @ pw[-1])
    pw = torch.stack(pw).flatten(1)
    ev, U = torch.linalg.eigh(pw @ pw.T)
    return (ev.clamp(min=0).sqrt()[:, None] * U.T).to(device=device, dtype=dtype)


def frobenius_sq(C, R):
    return torch.einsum("ij,ajrs->airs", R, C).pow(2).flatten(1).sum(1)
