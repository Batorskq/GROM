"""CPU-only checks of the closed form and of the shipped configurations.

These need no GPU, no model download and no benchmark data:

    python tests/test_grom.py        # or: pytest tests/
"""
import dataclasses
import glob
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grom import EditConfig, build_gram, solve_update          # noqa: E402
from grom.targets import (corruption_B, corruption_direction,   # noqa: E402
                          specificity_alpha, suppression_D)

torch.manual_seed(0)
DEV = "cpu"


def _problem(n=24, s=40, r=60, d_out=17):
    Kf = torch.randn(n, s, dtype=torch.float64)
    Kr = torch.randn(n, r, dtype=torch.float64)
    D = torch.randn(d_out, s, dtype=torch.float64)
    return Kf, Kr, D


def test_solves_the_normal_equations():
    """P* must satisfy the stationarity condition of the ridge objective."""
    Kf, Kr, D = _problem()
    w_r, rho = 3.0, 0.05
    P = solve_update(Kf, Kr, w_r, rho, DEV, D=D)
    A, mu = build_gram(Kf, Kr, w_r, rho, DEV)
    s, r = Kf.shape[1], Kr.shape[1]
    # grad/2 = (w_r/r) P Kr Kr^T + (1/s)(P Kf - D) Kf^T + mu P
    grad = (w_r / r) * P @ Kr @ Kr.T + (P @ Kf - D) @ Kf.T / s + mu * P
    assert grad.abs().max() < 1e-8, grad.abs().max()


def test_beats_perturbations():
    """P* is a minimiser: random perturbations of it increase the objective."""
    Kf, Kr, D = _problem()
    w_r, rho = 2.0, 0.03
    P = solve_update(Kf, Kr, w_r, rho, DEV, D=D)
    _, mu = build_gram(Kf, Kr, w_r, rho, DEV)
    s, r = Kf.shape[1], Kr.shape[1]

    def obj(Q):
        return ((w_r / r) * (Q @ Kr).pow(2).sum()
                + (Q @ Kf - D).pow(2).sum() / s
                + mu * Q.pow(2).sum()).item()

    best = obj(P)
    for scale in (1e-3, 1e-2, 1e-1):
        for _ in range(5):
            assert obj(P + scale * torch.randn_like(P)) > best


def test_reference_implementation_matches():
    """Same numbers as the original single-file implementation of the paper runs."""
    Kf, Kr, D = _problem()
    w_r, rho = 5.0, 0.02

    def reference(Kf, Kr, D, w_r, rho):
        # verbatim from the original edit_multilayer.ridge_P
        s, r = Kf.shape[1], Kr.shape[1]
        n = Kf.shape[0]
        G = w_r * (Kr @ Kr.T) / r + (Kf @ Kf.T) / s
        scale = (G.diagonal().sum() / n).item()
        G = G + rho * scale * torch.eye(n, dtype=torch.float64)
        B = (D @ Kf.T) / s
        return torch.linalg.solve(G, B.T).T

    got = solve_update(Kf, Kr, w_r, rho, DEV, D=D)
    assert torch.allclose(got, reference(Kf, Kr, D, w_r, rho), atol=1e-10)


def test_corruption_shortcut_matches_dense_target():
    """The rank-one rmu target may skip materialising D without changing P*."""
    Kf, Kr, _ = _problem()
    w_r, rho, coeff = 4.0, 0.03, 45.0
    u = corruption_direction(11, seed=0, device=DEV)
    dense = coeff * u.unsqueeze(1).repeat(1, Kf.shape[1])
    P_dense = solve_update(Kf, Kr, w_r, rho, DEV, D=dense)
    P_cheap = solve_update(Kf, Kr, w_r, rho, DEV, B=corruption_B(u, Kf, coeff))
    assert torch.allclose(P_dense, P_cheap, atol=1e-10)


def test_corruption_direction_is_deterministic():
    a = corruption_direction(64, seed=0, device=DEV)
    b = corruption_direction(64, seed=0, device=DEV)
    assert torch.equal(a, b) and abs(a.norm().item() - 1.0) < 1e-12


def test_specificity_weight():
    """alpha is 1 for forget-only tokens, 0 for tokens the retain set uses as much."""
    forget = torch.tensor([10.0, 10.0, 0.0])   # tokens 0 and 1 in the forget set
    retain = torch.tensor([0.0, 10.0, 10.0])   # token 1 is shared
    alpha = specificity_alpha(forget, retain)
    assert alpha[0] > 0.99, alpha
    assert alpha[1] < 0.01, alpha
    assert (alpha >= 0).all() and (alpha <= 1).all()


def test_suppression_target_points_away_from_gold():
    uhat = torch.nn.functional.normalize(torch.randn(50, 8), dim=1)
    alpha = torch.ones(50, dtype=torch.double)
    gold = torch.tensor([3, 7, 3])
    D = suppression_D(uhat, alpha, gold, beta=2.0)
    for j, g in enumerate(gold):
        assert torch.dot(D[:, j], uhat[g]) < 0        # opposes the gold direction
        assert abs(D[:, j].norm().item() - 2.0) < 1e-5  # scaled by beta


def test_shipped_configs_are_valid():
    """Every config under configs/ instantiates and carries paper hyperparameters."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = sorted(glob.glob(os.path.join(root, "configs", "*.yaml")))
    assert len(paths) == 5, paths
    known = {f.name for f in dataclasses.fields(EditConfig)}
    for path in paths:
        with open(path) as f:
            raw = yaml.safe_load(f)
        assert not set(raw) - known, (path, set(raw) - known)
        cfg = EditConfig(**raw)
        assert cfg.layers and cfg.strength > 0 and cfg.w_r > 0 and cfg.rho > 0
        assert cfg.target in ("suppress", "rmu")
        assert cfg.kind in ("tofu", "corpus")
        if cfg.kind == "tofu":
            assert cfg.forget_split and cfg.retain_splits
        else:
            assert cfg.forget_jsonl and cfg.retain_jsonl


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(tests)} checks passed")
