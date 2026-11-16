"""Weight-space attacks on an unlearned model.

Each attack is applied to every `nn.Linear` inside the transformer blocks (attention
and MLP projections). The embeddings and the LM head stay in full precision, as in
standard weight-only compression.

    rtn:<bits>     round-to-nearest weight-only quantization, asymmetric, per group
                   of 128 input channels (the GPTQ/AWQ storage format, without their
                   calibration)
    prune:<s>      unstructured magnitude pruning: the fraction s of each matrix's
                   smallest-magnitude weights is set to zero
    noise:<r>      additive Gaussian noise with std = r * std(W), per matrix
    none           the unperturbed model

An unlearning method that only hides the forget content behind a small, precise weight
offset is exposed by these attacks: the perturbation erases the offset and the
original behaviour returns. A method that removed the content is unaffected, like a
model retrained without the forget data.
"""
from typing import Iterator, Tuple

import torch
import torch.nn as nn

KINDS = ("none", "rtn", "prune", "noise")


def parse(spec: str) -> Tuple[str, float]:
    """'prune:0.3' -> ('prune', 0.3); 'none' -> ('none', 0.0)."""
    kind, _, value = spec.partition(":")
    if kind not in KINDS or (kind != "none" and not value):
        raise ValueError(f"bad attack {spec!r}; expected one of none, rtn:<bits>, "
                         "prune:<fraction>, noise:<relative std>")
    return kind, float(value) if value else 0.0


def block_linears(model) -> Iterator[Tuple[str, nn.Linear]]:
    """Every linear layer inside the transformer blocks."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and ".layers." in name:
            yield name, module


@torch.no_grad()
def quantize_rtn_(W: torch.Tensor, bits: int, group: int = 128) -> None:
    """In-place asymmetric round-to-nearest quantization of W (out, in) per group."""
    out_f, in_f = W.shape
    g = group if group > 0 and in_f % group == 0 else in_f
    w = W.float().view(out_f, in_f // g, g)
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    scale = ((hi - lo) / qmax).clamp_min(1e-10)
    zero = torch.round(-lo / scale)
    q = torch.clamp(torch.round(w / scale) + zero, 0, qmax)
    W.copy_(((q - zero) * scale).view(out_f, in_f).to(W.dtype))


@torch.no_grad()
def prune_magnitude_(W: torch.Tensor, sparsity: float) -> None:
    """In-place unstructured magnitude pruning of the `sparsity` fraction of W."""
    k = int(sparsity * W.numel())
    if k <= 0:
        return
    threshold = W.abs().flatten().float().kthvalue(k).values
    W.masked_fill_(W.abs().float() <= threshold, 0)


@torch.no_grad()
def add_noise_(W: torch.Tensor, rel_std: float, generator: torch.Generator) -> None:
    """In-place Gaussian noise with std = rel_std * std(W)."""
    std = W.float().std()
    noise = torch.randn(W.shape, generator=generator, device=W.device, dtype=torch.float32)
    W.add_((noise * (rel_std * std)).to(W.dtype))


@torch.no_grad()
def apply(model, spec: str, seed: int = 0) -> int:
    """Apply one attack to `model` in place; returns the number of matrices touched."""
    kind, value = parse(spec)
    if kind == "none":
        return 0
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    n = 0
    for _, module in block_linears(model):
        W = module.weight.data
        if kind == "rtn":
            quantize_rtn_(W, int(value))
        elif kind == "prune":
            prune_magnitude_(W, value)
        else:
            add_noise_(W, value, generator)
        n += 1
    return n


def snapshot(model) -> dict:
    """CPU copy of every attacked matrix, so each attack starts from the clean model."""
    return {name: m.weight.detach().to("cpu", copy=True) for name, m in block_linears(model)}


@torch.no_grad()
def restore(model, saved: dict) -> None:
    for name, module in block_linears(model):
        module.weight.data.copy_(saved[name].to(module.weight.device, non_blocking=True))
