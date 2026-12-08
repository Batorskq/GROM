"""Unlearning targets: what the edited layer should output on the forget keys.

Two targets cover the five benchmarks, matching the two ways forgetting is probed.

* `suppress` (TOFU, MUSE, ZsRE) -- logit-lens token suppression. Column j of D is
  -beta * alpha_j * uhat[g_j]: push the residual stream away from the unit unembedding
  direction of the memorised gold token g_j, scaled by the specificity weight alpha_j.
* `rmu` (WMDP) -- representation corruption. Every forget column is c * u for a single
  fixed random unit vector u, while retain keys stay anchored at zero.
"""
import torch

from .solver import solve_dtype


def specificity_alpha(forget_counts: torch.Tensor,
                      retain_counts: torch.Tensor) -> torch.Tensor:
    """alpha_v = max(0, 1 - rf(v)/ff(v)) over the vocabulary.

    Tokens the retain set relies on as much as the forget set get alpha ~ 0 and are
    left alone; tokens distinctive of the forget set get alpha ~ 1. Both arguments are
    raw vocabulary-sized token counts.
    """
    ff = forget_counts.double()
    ff = ff / ff.sum()
    rf = retain_counts.double()
    rf = rf / rf.sum().clamp_min(1)
    return (1.0 - rf / (ff + 1e-12)).clamp(0, 1)


def unit_unembeddings(model) -> torch.Tensor:
    """Row-normalised LM head: uhat[v] is the residual direction that most directly
    raises the logit of token v."""
    W = model.lm_head.weight.detach().float()
    return W / W.norm(dim=1, keepdim=True).clamp_min(1e-8)


def suppression_D(uhat: torch.Tensor, alpha: torch.Tensor, gold: torch.Tensor,
                  beta: float) -> torch.Tensor:
    """D[:, j] = -beta * alpha[g_j] * uhat[g_j]  -> (d_model, s)."""
    return -beta * alpha[gold].float().unsqueeze(0) * uhat[gold].T


def corruption_direction(d_out: int, seed: int, device: str) -> torch.Tensor:
    """The single fixed random unit vector u of the `rmu` target."""
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(d_out, generator=g, dtype=torch.float64)
    return (u / u.norm()).to(device, solve_dtype(device))


def corruption_B(u: torch.Tensor, Kf: torch.Tensor, coeff: float) -> torch.Tensor:
    """B = D Kf^T / s for the rank-one target D = c * u * 1^T, formed directly.

    Materialising D would cost (d_out, s); the outer product is (d_out, n) and exactly
    equal, since D Kf^T = c * u * (sum_j Kf[:, j])^T.
    """
    return (coeff / Kf.shape[1]) * torch.outer(u, Kf.sum(1))
