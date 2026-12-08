"""I-GROM: GROM whose forgetting holds for every matrix in a weight interval.

The attacked layer is W + P + Delta with |Delta_ik| <= E_ik (E >= 0, same shape as W).
For a forget key x_j with target d_j = t_j * uhat_j, the shift along the target is
exactly confined to (Lemma 3 of the spec)

    uhat_j^T (P + Delta) x_j  in  [uhat_j^T P x_j - kappa_j, uhat_j^T P x_j + kappa_j],
    kappa_j = |uhat_j|^T E |x_j|.

I-GROM asks the pessimistic end to reach t_j. That is the GROM objective with the
target moved outward, d_j^E = d_j + kappa_j uhat_j (Theorem 1), so the solve is the
same closed form as GROM with D replaced by D_E. With E = 0 it is exactly GROM.

Conventions follow `grom.solver`: keys are columns, Kf (n, s), Kr (n, r); targets are
columns, D (m, s); the update P is (m, n) and is added to `weight` (y = W x). w_f = 1.
"""
from typing import Optional, Tuple

import torch

from .solver import build_gram, solve_dtype


# --------------------------------------------------------------------------------------
# linear algebra
# --------------------------------------------------------------------------------------

def factor_gram(Kf: torch.Tensor, Kr: torch.Tensor, w_r: float, rho: float,
                device: str) -> Tuple[torch.Tensor, float, torch.Tensor]:
    """Return (A, mu, L) with L the Cholesky factor of A (never invert A)."""
    A, mu = build_gram(Kf, Kr, w_r, rho, device)
    return A, mu, torch.linalg.cholesky(A)


def solve_right(L: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """P = B A^{-1} given L = chol(A); B is (m, n)."""
    return torch.cholesky_solve(B.T.to(L.dtype), L).T


def target_B(D: torch.Tensor, Kf: torch.Tensor) -> torch.Tensor:
    """B = (w_f/s) D Kf^T with w_f = 1."""
    return (D @ Kf.T) / Kf.shape[1]


# --------------------------------------------------------------------------------------
# kappa and the shifted target
# --------------------------------------------------------------------------------------

def unit_targets(D: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (U, t, mask): U[:, j] = d_j/||d_j|| (zero column when d_j = 0)."""
    t = D.norm(dim=0)
    mask = t > 0
    U = torch.zeros_like(D)
    U[:, mask] = D[:, mask] / t[mask]
    return U, t, mask


def kappa(U: torch.Tensor, Kf: torch.Tensor, E: Optional[torch.Tensor] = None,
          eps: float = 0.0, chunk: int = 2048) -> torch.Tensor:
    """kappa_j = |u_j|^T E |x_j| for every forget column j -> (s,).

    `E=None` means the uniform interval E = eps * 1, for which kappa_j factorises as
    eps * ||u_j||_1 * ||x_j||_1 and costs O(s(m+n)). A general E costs O(smn) and is
    computed in chunks of `chunk` columns.
    """
    aU, aX = U.abs(), Kf.abs().to(U.dtype)
    if E is None:
        return eps * aU.sum(0) * aX.sum(0)
    E = E.to(U.device, U.dtype)
    out = torch.empty(U.shape[1], dtype=U.dtype, device=U.device)
    for a in range(0, U.shape[1], chunk):
        b = min(a + chunk, U.shape[1])
        out[a:b] = ((E.T @ aU[:, a:b]) * aX[:, a:b]).sum(0)
    return out


def interval_target(D: torch.Tensor, kap: torch.Tensor) -> torch.Tensor:
    """d_j^E = d_j + kappa_j uhat_j (Eq. 6); zero columns stay zero."""
    U, _, _ = unit_targets(D)
    return D + U * kap.to(D.dtype).unsqueeze(0)


# --------------------------------------------------------------------------------------
# solvers
# --------------------------------------------------------------------------------------

def igrom_update(Kf: torch.Tensor, Kr: torch.Tensor, D: torch.Tensor, w_r: float,
                 rho: float, device: str, E: Optional[torch.Tensor] = None,
                 eps: float = 0.0):
    """Closed-form I-GROM update (Algorithm 1) for one matrix.

    Returns (P_E, P_grom, kappa). `E` (m, n) is the radius matrix; `E=None` uses
    the uniform interval eps * 1.
    """
    dt = solve_dtype(device)
    Kf, Kr, D = Kf.to(device, dt), Kr.to(device, dt), D.to(device, dt)
    _, _, L = factor_gram(Kf, Kr, w_r, rho, device)
    U, _, _ = unit_targets(D)
    kap = kappa(U, Kf, E, eps)
    P_grom = solve_right(L, target_B(D, Kf))
    P_E = solve_right(L, target_B(interval_target(D, kap), Kf))
    return P_E, P_grom, kap


def igrom_path(Kf: torch.Tensor, Kr: torch.Tensor, D: torch.Tensor, w_r: float,
               rho: float, device: str, E0: Optional[torch.Tensor] = None):
    """Corollary 1: for E = eps * E0, P_E = P* + eps * C. Returns (P*, C, kappa0).

    One factorisation gives the whole eps-curve; `E0=None` means E0 = 1.
    """
    dt = solve_dtype(device)
    Kf, Kr, D = Kf.to(device, dt), Kr.to(device, dt), D.to(device, dt)
    _, _, L = factor_gram(Kf, Kr, w_r, rho, device)
    U, _, _ = unit_targets(D)
    kap0 = kappa(U, Kf, E0, eps=1.0)
    P_star = solve_right(L, target_B(D, Kf))
    C = solve_right(L, target_B(U * kap0.unsqueeze(0), Kf))
    return P_star, C, kap0


def head_suppression_D(gold: torch.Tensor, alpha_pos: torch.Tensor, beta: float,
                       vocab: int, dtype=torch.float64) -> torch.Tensor:
    """Dense LM-head target d_j = -beta alpha_j e_{g_j} -> (V, s). Small V only."""
    D = torch.zeros(vocab, gold.numel(), dtype=dtype, device=gold.device)
    D[gold, torch.arange(gold.numel(), device=gold.device)] = -beta * alpha_pos.to(dtype)
    return D


def igrom_head(Kf: torch.Tensor, Kr: torch.Tensor, gold: torch.Tensor,
               alpha_pos: torch.Tensor, beta: float, w_r: float, rho: float,
               device: str, E_head: Optional[torch.Tensor] = None, eps: float = 0.0):
    """LM-head token suppression, row-sparse (Listing 2).

    Kf: (n, s) final hidden states at forget positions, gold: (s,) gold tokens,
    alpha_pos: (s,) specificity weight of each position (alpha[gold]).
    Only rows {g_j : alpha_j > 0} of P are non-zero; returns (rows, P_rows, kappa)
    with P[rows] = P_rows. `E_head` (V, n), or None for the uniform eps * 1.
    """
    dt = solve_dtype(device)
    Kf, Kr = Kf.to(device, dt), Kr.to(device, dt)
    gold, alpha_pos = gold.to(device), alpha_pos.to(device, dt)
    s, n = Kf.shape[1], Kf.shape[0]
    _, _, L = factor_gram(Kf, Kr, w_r, rho, device)

    aX = Kf.abs()
    if E_head is None:
        kap = eps * aX.sum(0)
    else:
        kap = (E_head[gold].to(device, dt).T * aX).sum(0)      # E[g_j, :] . |x_j|

    m = alpha_pos > 0
    kap = kap * m
    coef = -(beta * alpha_pos + kap)                           # d_j^E = coef_j e_{g_j}
    rows, inv = torch.unique(gold[m], return_inverse=True)
    B = torch.zeros(len(rows), n, dtype=dt, device=device)
    B.index_add_(0, inv, coef[m, None] * Kf[:, m].T)
    B /= s
    return rows, solve_right(L, B), kap


def apply_update(weight: torch.Tensor, P: torch.Tensor, rows: Optional[torch.Tensor] = None):
    """Write W <- round(W + P) with a single rounding to weight.dtype.

    `grom.edit` does `W.add_(P.to(W.dtype))`, which rounds twice (P, then the sum).
    The bf16 radius 2^-8 |W + P| only covers one rounding, so I-GROM writes this way.
    """
    with torch.no_grad():
        if rows is None:
            weight.copy_((weight.to(P.dtype) + P.to(weight.device)).to(weight.dtype))
        else:
            rows = rows.to(weight.device)
            new = weight[rows].to(P.dtype) + P.to(weight.device)
            weight[rows] = new.to(weight.dtype)


# --------------------------------------------------------------------------------------
# influence audit (Section 9)
# --------------------------------------------------------------------------------------

def influence_delta(A: torch.Tensor, P_E: torch.Tensor, Kf: torch.Tensor,
                    D_E: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """P_E - P_{E,-i}: the update's dependence on the forget columns `idx` (Woodbury).

    Removing example i deletes its keys from the Gram matrix too, with lambda = 1/s
    and mu held fixed. Returns the (m, n) difference L_i R_i^T.
    """
    lam = 1.0 / Kf.shape[1]
    Ci, Di = Kf[:, idx], D_E[:, idx]
    R = torch.linalg.solve(A, Ci)                                    # A^{-1} C_i
    M = torch.eye(Ci.shape[1], dtype=A.dtype, device=A.device) - lam * Ci.T @ R
    B_minus = P_E - lam * Di @ R.T
    Lf = lam * (Di - torch.linalg.solve(M.T, (B_minus @ Ci).T).T)    # (.) M^{-1}
    return Lf @ R.T
