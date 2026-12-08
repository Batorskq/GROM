"""Closed-form solution of the GROM objective (Theorem 1 of the paper).

For an edited weight matrix W with per-token inputs ("keys") X_f (forget) and X_r
(retain), and an unlearning target D, GROM minimises

    min_P  (w_r/r) ||P X_r||_F^2 + (w_f/s) ||P X_f - D||_F^2 + mu ||P||_F^2

whose unique minimiser is

    P* = (w_f/s) D X_f^T A^{-1},
    A  = (w_r/r) X_r X_r^T + (w_f/s) X_f X_f^T + mu I.

The implementation fixes w_f = 1 (so `w_r` is the retain weight *relative* to the
forget term) and sets the ridge as mu = rho * mean(diag(A_unregularised)), which makes
`rho` scale-free across models and layers. Everything is solved in float64, except on
Apple MPS, which has no float64 and falls back to float32 (see `solve_dtype`).
"""
from typing import Tuple

import torch


def solve_dtype(device) -> torch.dtype:
    """float64 wherever the backend supports it; MPS has no float64, so float32 there."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


def build_gram(Kf: torch.Tensor, Kr: torch.Tensor, w_r: float, rho: float,
               device: str) -> Tuple[torch.Tensor, float]:
    """Return (A, mu): the regularised Gram matrix and the ridge coefficient used.

    Kf: (n, s) forget keys, Kr: (n, r) retain keys, both as columns.
    """
    dtype = solve_dtype(device)
    Kf = Kf.to(device, dtype)
    Kr = Kr.to(device, dtype)
    s, r, n = Kf.shape[1], Kr.shape[1], Kf.shape[0]
    A = w_r * (Kr @ Kr.T) / r + (Kf @ Kf.T) / s
    mu = rho * (A.diagonal().sum() / n).item()
    A = A + mu * torch.eye(n, dtype=dtype, device=device)
    return A, mu


def solve_update(Kf: torch.Tensor, Kr: torch.Tensor, w_r: float, rho: float,
                 device: str, D: torch.Tensor = None,
                 B: torch.Tensor = None) -> torch.Tensor:
    """Return P* = B A^{-1} with B = D X_f^T / s.

    Pass either the target matrix `D` (d_out, s) or, when D has structure that makes
    it wasteful to materialise, the already-formed `B` (d_out, n); see
    `grom.targets.corruption_B`.
    """
    if (D is None) == (B is None):
        raise ValueError("pass exactly one of D or B")
    A, _ = build_gram(Kf, Kr, w_r, rho, device)
    if B is None:
        Kf = Kf.to(device, A.dtype)
        B = (D.to(device, A.dtype) @ Kf.T) / Kf.shape[1]
    else:
        B = B.to(device, A.dtype)
    # solve A^T x^T = B^T, i.e. x = B A^{-1} (A is symmetric, so A^T = A)
    return torch.linalg.solve(A, B.T).T
