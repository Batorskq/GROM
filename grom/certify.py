"""Certificates (Section 8) and the exact adversaries that certificates are tested against.

Everything here takes already-written weights and is meant to run in float64, on CPU if
the edit ran on MPS (float32 there): certificates are margins, and rounding moves them.
Weights are perturbed as W~ + Delta with |Delta| <= E, keys held fixed.
"""
from typing import Optional

import torch


# --------------------------------------------------------------------------------------
# shift certificate (any edited matrix, Eq. 8)
# --------------------------------------------------------------------------------------

def target_shift(P: torch.Tensor, Kf: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """uhat_j^T P x_j for every forget column -> (s,)."""
    return (U * (P @ Kf)).sum(0)


def worst_shift(P, Kf, U, kap) -> torch.Tensor:
    """Pessimistic end of the shift interval: uhat_j^T P x_j - kappa_j (Eq. 4)."""
    return target_shift(P, Kf, U) - kap


def shift_cert_radius(P: torch.Tensor, Kf: torch.Tensor, D: torch.Tensor,
                      kap0: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Largest eps with uhat_j^T (P + Delta) x_j >= gamma t_j for all |Delta| <= eps E0.

    `kap0` is kappa computed with E0 (eps = 1). Positions with d_j = 0 get 0.
    """
    t = D.norm(dim=0)
    mask = t > 0
    U = torch.zeros_like(D)
    U[:, mask] = D[:, mask] / t[mask]
    margin = target_shift(P, Kf, U) - gamma * t
    rad = torch.where(kap0 > 0, margin / kap0.clamp_min(1e-300),
                      torch.where(margin >= 0, torch.inf, 0.0))
    return torch.where(mask & (margin >= 0), rad, torch.zeros_like(rad))


def extremal_delta(u: torch.Tensor, x: torch.Tensor, E: torch.Tensor,
                   sign: float = 1.0) -> torch.Tensor:
    """The Delta attaining +/- kappa in Lemma 3: sign * E * sign(u x^T)."""
    return sign * E * torch.sign(torch.outer(u, x))


# --------------------------------------------------------------------------------------
# LM-head argmax certificate (exact, Lemma 4)
# --------------------------------------------------------------------------------------

def _rho(E0: Optional[torch.Tensor], Xc: torch.Tensor, V: int) -> torch.Tensor:
    if E0 is None:                                     # E0 = 1: rho_v = ||x||_1
        return Xc.abs().sum(0, keepdim=True).expand(V, -1)
    return E0.to(Xc.dtype) @ Xc.abs()


def head_cert_radius(W: torch.Tensor, X: torch.Tensor, gold: torch.Tensor,
                     E0: Optional[torch.Tensor] = None, chunk: int = 256) -> torch.Tensor:
    """Exact radius eps_j (Eq. 9): for every |Delta| <= eps E0, g_j is not the argmax.

    W: (V, n) written head, X: (n, s) final hidden states, gold: (s,).
    0 where g_j is already the argmax of the unperturbed logits.
    """
    V, s = W.shape[0], X.shape[1]
    out = torch.zeros(s, dtype=W.dtype, device=W.device)
    for a in range(0, s, chunk):
        b = min(a + chunk, s)
        Xc, g = X[:, a:b].to(W.dtype), gold[a:b]
        cols = torch.arange(b - a, device=W.device)
        z = W @ Xc                                     # (V, c)
        r0 = _rho(E0, Xc, V)
        gap = z - z[g, cols]
        den = r0 + r0[g, cols]
        ok = gap > 0
        ok[g, cols] = False
        ratio = torch.where(ok, gap / den, torch.full_like(gap, -torch.inf))
        out[a:b] = ratio.amax(0).clamp_min(0)
    return out


def head_certified(W: torch.Tensor, X: torch.Tensor, gold: torch.Tensor,
                   E: Optional[torch.Tensor] = None, eps: float = 0.0,
                   chunk: int = 256) -> torch.Tensor:
    """Lemma 4 for one fixed E: max_{k != g}(z_k - rho_k) > z_g + rho_g -> bool (s,)."""
    V, s = W.shape[0], X.shape[1]
    out = torch.zeros(s, dtype=torch.bool, device=W.device)
    for a in range(0, s, chunk):
        b = min(a + chunk, s)
        Xc, g = X[:, a:b].to(W.dtype), gold[a:b]
        cols = torch.arange(b - a, device=W.device)
        z = W @ Xc
        r = _rho(E, Xc, V) * (eps if E is None else 1.0)
        lo = z - r
        lo[g, cols] = -torch.inf
        out[a:b] = lo.amax(0) > z[g, cols] + r[g, cols]
    return out


def head_worst_delta(x: torch.Tensor, g: int, E: torch.Tensor) -> torch.Tensor:
    """The adversary from the proof of Lemma 4: raise row g by E[g] sign(x), lower the rest."""
    sx = torch.sign(x).unsqueeze(0)
    Delta = -E * sx
    Delta[g] = E[g] * sx[0]
    return Delta


def head_worst_logits(W: torch.Tensor, x: torch.Tensor, g: int,
                      E: Optional[torch.Tensor] = None, eps: float = 0.0) -> torch.Tensor:
    """Logits under `head_worst_delta`, without materialising Delta (V x n)."""
    z = W @ x.to(W.dtype)
    r = eps * x.abs().sum() * torch.ones_like(z) if E is None else E.to(W.dtype) @ x.abs().to(W.dtype)
    out = z - r
    out[g] = z[g] + r[g]
    return out


def per_example(values: torch.Tensor, example_id: torch.Tensor, n_examples: int) -> torch.Tensor:
    """Max over the positions of each example (an example is certified against verbatim
    greedy extraction as soon as one of its positions is)."""
    out = torch.zeros(n_examples, dtype=values.dtype, device=values.device)
    return out.scatter_reduce(0, example_id, values, reduce="amax", include_self=True)
