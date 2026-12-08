"""CPU-only checks of I-GROM (spec Section 11, plus the interval-soundness checks).

    python tests/test_igrom.py        # or: pytest tests/

1  E = 0 reduces to GROM            6  Woodbury influence audit
2  closed form minimises L_E (5)    7  row-sparse LM head == dense solve
3  Lemma 3: kappa is the exact max  8  each radius E covers its quantizer
4  linearity in eps (Cor. 1)        9  certificates survive the bf16 write
5  Lemma 4: exact argmax radius     10 I-GROM certifies more than GROM
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grom import build_gram                                       # noqa: E402
from grom import certify, radii                                   # noqa: E402
from grom.interval import (apply_update, head_suppression_D,      # noqa: E402
                           igrom_head, igrom_path, igrom_update, influence_delta,
                           interval_target, kappa, unit_targets)

DEV = "cpu"
DT = torch.float64


def _problem(m=20, n=30, s=100, r=120, n_zero=10, e_scale=0.01, seed=0, retain_rank=None):
    g = torch.Generator().manual_seed(seed)
    Kf = torch.randn(n, s, generator=g, dtype=DT)
    Kr = torch.randn(n, r, generator=g, dtype=DT)
    if retain_rank is not None:                         # retain keys in a subspace
        Kr[retain_rank:] = 0.0
    D = torch.randn(m, s, generator=g, dtype=DT)
    D[:, :n_zero] = 0.0                                  # alpha_j = 0 positions
    E = e_scale * torch.rand(m, n, generator=g, dtype=DT)
    return Kf, Kr, D, E


def _head_problem(V=40, n=25, s=60, r=150, seed=1, beta=6.0):
    """A head with memorised gold tokens (gold = argmax of the original logits)."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(V, n, generator=g, dtype=DT) / n ** 0.5
    Kf = torch.randn(n, s, generator=g, dtype=DT)
    Kr = torch.randn(n, r, generator=g, dtype=DT)
    gold = (W @ Kf).argmax(0)
    alpha = torch.rand(s, generator=g, dtype=DT)
    alpha[:5] = 0.0
    return W, Kf, Kr, gold, alpha, beta


def _L_E(P, Kf, Kr, D, kap, w_r, mu):
    """Eq. (5) written with the parallel / perpendicular split, without D_E."""
    U, t, mask = unit_targets(D)
    Pf = P @ Kf
    par = (U * Pf).sum(0)
    perp = Pf - U * par
    forget = torch.where(mask, (par - kap - t) ** 2 + perp.pow(2).sum(0), Pf.pow(2).sum(0))
    return (w_r / Kr.shape[1]) * (P @ Kr).pow(2).sum() + forget.mean() + mu * P.pow(2).sum()


# ----------------------------------------------------------------------------- 1
def test_reduces_to_grom():
    Kf, Kr, D, E = _problem()
    P_E, P_g, kap = igrom_update(Kf, Kr, D, 5.0, 0.03, DEV, E=torch.zeros_like(E))
    assert torch.allclose(P_E, P_g, atol=1e-12) and kap.abs().max() == 0
    P_E, P_g, _ = igrom_update(Kf, Kr, D, 5.0, 0.03, DEV, E=None, eps=0.0)
    assert torch.allclose(P_E, P_g, atol=1e-12)


# ----------------------------------------------------------------------------- 2
def test_closed_form_minimises_interval_objective():
    Kf, Kr, D, E = _problem()
    w_r, rho = 3.0, 0.05
    P_E, P_g, kap = igrom_update(Kf, Kr, D, w_r, rho, DEV, E=E)
    _, mu = build_gram(Kf, Kr, w_r, rho, DEV)

    # stationarity of (5) at the closed form
    Q = P_E.clone().requires_grad_(True)
    _L_E(Q, Kf, Kr, D, kap, w_r, mu).backward()
    assert Q.grad.abs().max() < 1e-9, Q.grad.abs().max()

    # an iterative solver started from zero lands on the same point
    Q = torch.zeros_like(P_E, requires_grad=True)
    opt = torch.optim.LBFGS([Q], lr=1, max_iter=2000, tolerance_grad=1e-12,
                            tolerance_change=1e-15, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = _L_E(Q, Kf, Kr, D, kap, w_r, mu)
        loss.backward()
        return loss
    opt.step(closure)
    rel = (Q.detach() - P_E).norm() / P_E.norm()
    assert rel < 1e-6, rel
    # and GROM's P* is strictly worse on the interval objective when E > 0
    assert _L_E(P_g, Kf, Kr, D, kap, w_r, mu) > _L_E(P_E, Kf, Kr, D, kap, w_r, mu)


# ----------------------------------------------------------------------------- 3
def test_lemma3_kappa_is_exact_max():
    Kf, _, D, E = _problem()
    U, _, _ = unit_targets(D)
    kap = kappa(U, Kf, E)
    g = torch.Generator().manual_seed(3)
    for j in (10, 37, 99):
        u, x = U[:, j], Kf[:, j]
        hi = u @ certify.extremal_delta(u, x, E, +1.0) @ x
        lo = u @ certify.extremal_delta(u, x, E, -1.0) @ x
        assert abs(hi - kap[j]) < 1e-12 and abs(lo + kap[j]) < 1e-12
        N = 10000
        uni = (2 * torch.rand(N, *E.shape, generator=g, dtype=DT) - 1) * E
        vert = torch.sign(torch.rand(N, *E.shape, generator=g, dtype=DT) - 0.5) * E
        for Delta in (uni, vert):
            vals = torch.einsum("i,nik,k->n", u, Delta, x)
            assert vals.abs().max() <= kap[j] + 1e-12
    # uniform E = eps 1 factorises
    eps = 0.007
    assert torch.allclose(kappa(U, Kf, None, eps), kappa(U, Kf, eps * torch.ones_like(E)),
                          atol=1e-12)


# ----------------------------------------------------------------------------- 4
def test_linear_in_eps():
    Kf, Kr, D, E0 = _problem()
    for base in (E0, None):
        P_star, C, kap0 = igrom_path(Kf, Kr, D, 4.0, 0.03, DEV, E0=base)
        for eps in (0.0, 0.3, 1.0, 4.0):
            E = None if base is None else eps * base
            P_E, _, kap = igrom_update(Kf, Kr, D, 4.0, 0.03, DEV, E=E, eps=eps)
            assert torch.allclose(P_star + eps * C, P_E, atol=1e-10)
            assert torch.allclose(eps * kap0, kap, atol=1e-12)


# ----------------------------------------------------------------------------- 5
def _head_edit(W, Kf, Kr, gold, alpha, beta, w_r=2.0, rho=0.03, E=None, eps=0.0):
    rows, P_rows, _ = igrom_head(Kf, Kr, gold, alpha, beta, w_r, rho, DEV, E_head=E, eps=eps)
    W2 = W.clone()
    W2[rows] += P_rows
    return W2


def test_lemma4_argmax_certificate_is_exact():
    W, Kf, Kr, gold, alpha, beta = _head_problem()
    W2 = _head_edit(W, Kf, Kr, gold, alpha, beta)
    V, n = W.shape
    g = torch.Generator().manual_seed(5)
    for E0 in (None, torch.rand(V, n, generator=g, dtype=DT)):
        rad = certify.head_cert_radius(W2, Kf, gold, E0)
        idx = torch.nonzero(rad > 0).flatten()
        assert len(idx) >= 10, "the edit should certify a fair share of positions"
        E0m = torch.ones(V, n, dtype=DT) if E0 is None else E0
        for j in idx[:15].tolist():
            x, gj = Kf[:, j], int(gold[j])
            # the closed-form worst logits are those of the explicit adversary
            E = 0.99 * rad[j] * E0m
            Delta = certify.head_worst_delta(x, gj, E)
            assert torch.allclose((W2 + Delta) @ x, certify.head_worst_logits(W2, x, gj, E))
            # below the radius: worst, random-vertex and uniform Delta all fail
            assert certify.head_worst_logits(W2, x, gj, E).argmax() != gj
            for _ in range(200):
                s = torch.sign(torch.rand(V, n, generator=g, dtype=DT) - 0.5)
                assert ((W2 + s * E) @ x).argmax() != gj
                u = (2 * torch.rand(V, n, generator=g, dtype=DT) - 1)
                assert ((W2 + u * E) @ x).argmax() != gj
            assert certify.head_certified(W2, x[:, None], gold[j:j + 1], E)[0]
            # just above it the proof's construction recovers g
            E = 1.01 * rad[j] * E0m
            assert certify.head_worst_logits(W2, x, gj, E).argmax() == gj
            assert not certify.head_certified(W2, x[:, None], gold[j:j + 1], E)[0]


# ----------------------------------------------------------------------------- 6
def test_woodbury_influence_audit():
    Kf, Kr, D, E = _problem()
    w_r, rho = 3.0, 0.03
    A, mu = build_gram(Kf, Kr, w_r, rho, DEV)
    U, _, _ = unit_targets(D)
    D_E = interval_target(D, kappa(U, Kf, E))
    s = Kf.shape[1]
    P_E = (D_E @ Kf.T / s) @ torch.linalg.inv(A)
    for i in range(0, 100, 20):                         # examples of 5 positions
        idx = torch.arange(i, i + 5)
        keep = torch.ones(s, dtype=torch.bool)
        keep[idx] = False
        A_minus = A - Kf[:, idx] @ Kf[:, idx].T / s     # lambda = 1/s, mu fixed
        P_minus = torch.linalg.solve(A_minus, (D_E[:, keep] @ Kf[:, keep].T / s).T).T
        got = influence_delta(A, P_E, Kf, D_E, idx)
        assert torch.allclose(got, P_E - P_minus, atol=1e-10), (got - P_E + P_minus).abs().max()


# ----------------------------------------------------------------------------- 7
def test_head_rows_match_dense_solve():
    W, Kf, Kr, gold, alpha, beta = _head_problem()
    V, n = W.shape
    E = 0.02 * torch.rand(V, n, generator=torch.Generator().manual_seed(7), dtype=DT)
    D = head_suppression_D(gold, alpha, beta, V)
    for kw in ({"E": E}, {"E": None, "eps": 0.01}):
        P, _, kap_dense = igrom_update(Kf, Kr, D, 2.0, 0.03, DEV, **kw)
        rows, P_rows, kap = igrom_head(Kf, Kr, gold, alpha, beta, 2.0, 0.03, DEV,
                                       E_head=kw["E"], eps=kw.get("eps", 0.0))
        assert torch.allclose(P[rows], P_rows, atol=1e-10)
        other = torch.ones(V, dtype=torch.bool)
        other[rows] = False
        assert P[other].abs().max() < 1e-12
        assert torch.allclose(kap, kap_dense, atol=1e-12)


# ----------------------------------------------------------------------------- 8
def _weights(seed=8, m=64, n=200):
    g = torch.Generator().manual_seed(seed)
    W = 0.02 * torch.distributions.StudentT(3.0).sample((m, n)).double()
    W[0, :17] = 0.0                                     # an all-but-zero group
    W[1, 5] = 1e-9                                      # tiny value
    W[2, 40] = 0.5                                      # outlier
    return W + 1e-4 * torch.randn(m, n, generator=g, dtype=DT)


def _covered(Q, W, E):
    err = (Q - W).abs()
    return bool((err <= E * (1 + 1e-12) + 1e-300).all()), float((err / E.clamp_min(1e-300)).max())


def test_radii_cover_quantizers():
    W = _weights()
    cases = {
        "bf16": (radii.q_bf16(W), radii.bf16(W)),
        "int8/row": (radii.q_absmax_int(W, 8), radii.absmax_int(W, 8)),
        "int4/g32": (radii.q_absmax_int(W, 4, 32), radii.absmax_int(W, 4, 32)),
        "int4/g128": (radii.q_absmax_int(W, 4, 128), radii.absmax_int(W, 4, 128)),
        "nf4/b64": (radii.q_nf4(W, 64), radii.nf4(W, 64)),
    }
    for name, (Q, E) in cases.items():
        ok, tight = _covered(Q, W, E)
        assert ok, f"{name}: radius does not cover the quantizer (max err/E={tight:.4f})"
        assert tight > 0.5, f"{name}: radius is loose (max err/E={tight:.3f})"
    # a quantizer whose output is stored in bf16 needs the composed radius
    for bits, group in ((8, None), (4, 32)):
        Q = radii.q_bf16(radii.q_absmax_int(W, bits, group))
        E = radii.then_bf16(radii.absmax_int(W, bits, group), W)
        assert _covered(Q, W, E)[0]
    Q = radii.q_bf16(radii.q_nf4(W))
    assert _covered(Q, W, radii.then_bf16(radii.nf4(W), W))[0]

    try:                                                # the real library, where available
        import bitsandbytes.functional as bnbf          # noqa: F401
        if torch.cuda.is_available():
            w = W[:, :192].float().cuda().contiguous()
            q, st = bnbf.quantize_4bit(w, blocksize=64, quant_type="nf4")
            Q = bnbf.dequantize_4bit(q, st).double().cpu()
            assert _covered(Q, w.double().cpu(), radii.nf4(w.double().cpu(), 64))[0]
    except ImportError:
        pass


# ----------------------------------------------------------------------------- 9
def test_certificate_survives_bf16_write():
    W, Kf, Kr, gold, alpha, beta = _head_problem(seed=9)
    W = W.to(torch.bfloat16).double()                  # the model is stored in bf16
    rows, P_rows, _ = igrom_head(Kf, Kr, gold, alpha, beta, 2.0, 0.03, DEV)
    W_float = W.clone()
    W_float[rows] += P_rows                            # what the solver intended

    stored = W.to(torch.bfloat16)
    apply_update(stored, P_rows, rows)                 # single rounding
    W_saved = stored.double()
    assert _covered(W_saved, W_float, radii.bf16(W_float))[0]

    # the GROM write path (round P, then round the sum) is not covered by 2^-8 |W + P|
    naive = W.to(torch.bfloat16)
    naive[rows] += P_rows.to(torch.bfloat16)
    ok_naive, worst = _covered(naive.double(), W_float, radii.bf16(W_float))
    print(f"    [info] W.add_(P.to(bf16)) covered by E_bf16: {ok_naive} (max err/E={worst:.2f})")

    eps = float(certify.head_cert_radius(W_saved, Kf, gold).median())
    assert eps > 0
    E = eps * torch.ones_like(W)
    # (a) certificate on the saved weights holds against the exact adversary
    cert_a = certify.head_certified(W_saved, Kf, gold, E)
    # (b) certificate on the float weights with E + E_bf16 also holds on the saved ones
    cert_b = certify.head_certified(W_float, Kf, gold, E + radii.bf16(W_float))
    for cert in (cert_a, cert_b):
        assert cert.sum() > 0
        for j in torch.nonzero(cert).flatten().tolist():
            z = certify.head_worst_logits(W_saved, Kf[:, j], int(gold[j]), E)
            assert z.argmax() != gold[j]


# ----------------------------------------------------------------------------- 10
def test_interval_edit_certifies_more_than_grom():
    gamma = 0.9
    # separable forget keys (exact fit possible) and an over-determined, overlapping case
    for (n, s, rho, rank) in ((80, 30, 1e-4, 40), (30, 200, 0.03, None)):
        Kf, Kr, D, E = _problem(m=20, n=n, s=s, r=200, n_zero=0, e_scale=0.01, seed=10,
                                retain_rank=rank)
        P_E, P_g, kap = igrom_update(Kf, Kr, D, 1.0, rho, DEV, E=E)
        U, t, _ = unit_targets(D)
        ws_E = certify.worst_shift(P_E, Kf, U, kap)
        ws_g = certify.worst_shift(P_g, Kf, U, kap)
        frac_E = (ws_E >= gamma * t).double().mean()
        frac_g = (ws_g >= gamma * t).double().mean()
        print(f"    [info] n={n} s={s}: certified@{gamma}t  GROM {frac_g:.2f}  "
              f"I-GROM {frac_E:.2f}; mean worst shift / t  {(ws_g / t).mean():.3f} -> "
              f"{(ws_E / t).mean():.3f}")
        assert ws_E.mean() > ws_g.mean()
        assert frac_E >= frac_g
        if s < n:                                           # near-exact fit
            assert frac_E > 0.9 and frac_g < frac_E
        # the shift certificate radius agrees with the worst-shift sign
        _, _, kap0 = igrom_path(Kf, Kr, D, 1.0, rho, DEV, E0=E)
        rad = certify.shift_cert_radius(P_E, Kf, D, kap0, gamma)
        assert torch.equal(rad >= 1.0, ws_E >= gamma * t)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(tests)} checks passed")
