"""Radius matrices E (Section 7.2) and the reference quantizers they must cover.

Every builder takes the matrix that will actually be perturbed, W~ = W + P (or the
untouched W for a GROM baseline), and returns E >= 0 of the same shape with
|Q(W~) - W~| <= E elementwise for the matching quantizer Q below. The quantizers are
reference implementations used to check that claim (tests) and to run real
in-the-box attacks (experiments); they work in float64 and return float64.

Groups run along the input dimension (columns) inside one row, which is how
absmax-group quantizers lay out `nn.Linear.weight` (m, n). bitsandbytes NF4 blocks
the flattened tensor; that is the same grouping whenever n is a multiple of the block.
"""
import torch

BF16_U = 2.0 ** -8            # unit roundoff of bfloat16 (8 significant bits)

# bitsandbytes / QLoRA NF4 code, normalised to [-1, 1]
NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982251167297, 0.5626170039176941, 0.7229568362236023, 1.0],
    dtype=torch.float64)
NF4_GAMMA_MAX = float((NF4_CODE[1:] - NF4_CODE[:-1]).max())   # largest gap between levels


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def group_absmax(W: torch.Tensor, group=None) -> torch.Tensor:
    """Per-element absmax of its group (row-wise groups of `group` columns).

    `group=None` uses the whole row. A ragged last group is handled by padding.
    """
    aW = W.abs().double()
    m, n = aW.shape
    if group is None or group >= n:
        return aW.amax(1, keepdim=True).expand(m, n).clone()
    pad = (-n) % group
    if pad:
        aW = torch.cat([aW, aW.new_zeros(m, pad)], 1)
    g = aW.view(m, -1, group).amax(2, keepdim=True)
    return g.expand(-1, -1, group).reshape(m, -1)[:, :n].clone()


# --------------------------------------------------------------------------------------
# radius builders
# --------------------------------------------------------------------------------------

def uniform(shape, eps: float, dtype=torch.float64, device="cpu") -> torch.Tensor:
    return torch.full(shape, float(eps), dtype=dtype, device=device)


def relative(W: torch.Tensor, eta: float) -> torch.Tensor:
    return eta * W.abs().double()


def bf16(W: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest to bfloat16: |fl(w) - w| <= 2^-8 |w| (normal range)."""
    return BF16_U * W.abs().double()


def absmax_int(W: torch.Tensor, bits: int, group=None) -> torch.Tensor:
    """Symmetric b-bit absmax: step delta = absmax/(2^(b-1)-1), error <= delta/2."""
    return group_absmax(W, group) / (2 ** (bits - 1) - 1) / 2


def nf4(W: torch.Tensor, block: int = 64) -> torch.Tensor:
    """NF4 with fp32 block scales and no double quantization of the scales."""
    return 0.5 * NF4_GAMMA_MAX * group_absmax(W, block)


def then_bf16(E_q: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Radius of bf16(Q(W)) around W, given the radius E_q of Q.

    |bf16(q) - w| <= |q - w| + 2^-8 |q| <= E_q + 2^-8 (|w| + E_q). The plain sum
    E_q + 2^-8 |w| from the spec misses the 2^-8 E_q term.
    """
    return E_q + BF16_U * (W.abs().double() + E_q)


# --------------------------------------------------------------------------------------
# reference quantizers (dequantized output, float64)
# --------------------------------------------------------------------------------------

def q_bf16(W: torch.Tensor) -> torch.Tensor:
    # the same cast `apply_update` performs when it writes W + P
    return W.to(torch.bfloat16).double()


def q_absmax_int(W: torch.Tensor, bits: int, group=None) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    step = group_absmax(W, group) / qmax
    step = torch.where(step > 0, step, torch.ones_like(step))
    return (torch.round(W.double() / step).clamp(-qmax, qmax) * step)


def q_nf4(W: torch.Tensor, block: int = 64) -> torch.Tensor:
    am = group_absmax(W, block)
    am = torch.where(am > 0, am, torch.ones_like(am))
    code = NF4_CODE.to(W.device)
    x = (W.double() / am).unsqueeze(-1)
    q = code[(x - code).abs().argmin(-1)]
    return q * am
