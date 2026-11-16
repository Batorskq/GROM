"""CPU-only checks of the weight-space attacks in relearning_attacks/perturbations.py.

    python tests/test_perturbations.py    # or: pytest tests/
"""
import os
import sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "relearning_attacks"))

import perturbations as pt                                             # noqa: E402

torch.manual_seed(0)


def tiny_model():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50, hidden_size=128, intermediate_size=256,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                      tie_word_embeddings=False)
    return LlamaForCausalLM(cfg).eval()


def test_rtn_uses_at_most_2_to_the_bits_levels_per_group():
    W = torch.randn(8, 256)
    Q = W.clone()
    pt.quantize_rtn_(Q, bits=3, group=128)
    for row in Q.view(8, 2, 128).reshape(-1, 128):
        assert row.unique().numel() <= 2 ** 3
    assert (Q - W).abs().max() < (W.max() - W.min()) / 2 ** 3


def test_rtn_error_shrinks_with_bits():
    W = torch.randn(64, 256)
    errors = []
    for bits in (3, 4, 6, 8):
        Q = W.clone()
        pt.quantize_rtn_(Q, bits)
        errors.append((Q - W).norm().item())
    assert errors == sorted(errors, reverse=True)


def test_magnitude_pruning_zeroes_the_smallest_weights():
    W = torch.randn(32, 64)
    P = W.clone()
    pt.prune_magnitude_(P, 0.3)
    zeroed = P == 0
    assert abs(zeroed.float().mean().item() - 0.3) < 1e-3
    assert W[zeroed].abs().max() <= W[~zeroed].abs().min()
    assert torch.equal(P[~zeroed], W[~zeroed])


def test_noise_has_the_requested_relative_std():
    W = torch.randn(256, 256)
    N = W.clone()
    pt.add_noise_(N, 0.1, torch.Generator().manual_seed(0))
    assert abs((N - W).std().item() / W.std().item() - 0.1) < 0.01


def test_attacks_touch_only_block_linears():
    model = tiny_model()
    head = model.lm_head.weight.detach().clone()
    emb = model.model.embed_tokens.weight.detach().clone()
    q = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    n = pt.apply(model, "prune:0.5")
    assert n == 2 * 7                       # q, k, v, o, gate, up, down per layer
    assert torch.equal(model.lm_head.weight, head)
    assert torch.equal(model.model.embed_tokens.weight, emb)
    assert not torch.equal(model.model.layers[0].self_attn.q_proj.weight, q)


def test_snapshot_restore_round_trip():
    model = tiny_model()
    clean = pt.snapshot(model)
    before = {k: v.clone() for k, v in clean.items()}
    for spec in ("rtn:3", "noise:0.2", "prune:0.5"):
        pt.restore(model, clean)
        pt.apply(model, spec)
    pt.restore(model, clean)
    for name, m in pt.block_linears(model):
        assert torch.equal(m.weight, before[name])


def test_parse():
    assert pt.parse("none") == ("none", 0.0)
    assert pt.parse("rtn:4") == ("rtn", 4.0)
    assert pt.parse("prune:0.3") == ("prune", 0.3)
    for bad in ("rtn", "prune:", "dropout:0.1"):
        try:
            pt.parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should be rejected")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} perturbation checks passed")
