"""CPU-only checks of the streaming (sequential-unlearning) solve.

A tiny randomly initialised Llama stands in for the target model, so these need no GPU,
no download and no benchmark data:

    python tests/test_streaming.py        # or: pytest tests/
"""
import os
import sys

import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "sequential_unlearning"))

from grom import solve_update                                          # noqa: E402
from grom.data import flat_counts, text_windows                        # noqa: E402
from grom.keys import forward_collect                                  # noqa: E402
from grom.targets import (corruption_B, corruption_direction,          # noqa: E402
                          specificity_alpha, suppression_D, unit_unembeddings)
from run_stream import split_evenly                                    # noqa: E402
from streaming import GROMStream                                       # noqa: E402

DEV = "cpu"
VOCAB = 50
LAYERS = [0, 1]
W_R, RHO = 3.0, 0.05


class Tok:
    pad_token_id = 0
    eos_token_id = 1


def tiny_model():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=16, intermediate_size=24,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=64, tie_word_embeddings=False)
    return LlamaForCausalLM(cfg).eval()


def sequences(n, seed):
    """n random 'QA pairs': token ids, prompt lengths, and gold next tokens."""
    g = torch.Generator().manual_seed(seed)
    ids, lps, gold = [], [], []
    for _ in range(n):
        length = int(torch.randint(6, 12, (1,), generator=g))
        seq = torch.randint(2, VOCAB, (length,), generator=g).tolist()
        lp = int(torch.randint(2, length - 1, (1,), generator=g))
        ids.append(seq)
        lps.append(lp)
        gold.append([seq[p + 1] for p in range(lp - 1, length - 1)])
    return ids, lps, gold


def requests():
    """Three requests of four sequences each (one key-collection batch per request)."""
    return [sequences(4, seed) for seed in (1, 2, 3)]


def retain():
    ids, lps, gold = sequences(12, seed=9)
    return ids, lps, flat_counts(gold, VOCAB)


def stream_over(model, reqs, target="suppress"):
    stream = GROMStream(model, LAYERS, W_R, RHO, target=target, device=DEV, batch_size=4)
    ri, rl, rc = retain()
    stream.add_retain(Tok, ri, rl, rc)
    for ids, lps, gold in reqs:
        stream.absorb(Tok, ids, lps, gold)
    return stream


def batch_edit(model, reqs, layer, target="suppress", float32_target=False):
    """The batch GROM edit on the union of all requests, from raw keys (grom.solver).

    `grom.targets.suppression_D` forms D in float32, which is all the batch edit needs;
    the exactness checks build the same D in float64 so that only the solve differs.
    """
    ids = [x for r in reqs for x in r[0]]
    lps = [x for r in reqs for x in r[1]]
    gold = [x for r in reqs for x in r[2]]
    ri, rl, rc = retain()
    down_proj = model.model.layers[layer].mlp.down_proj
    Kf, _ = forward_collect(model, Tok, ids, lps, DEV, module=down_proj, bs=4)
    Kr, _ = forward_collect(model, Tok, ri, rl, DEV, module=down_proj, bs=4)
    if target == "rmu":
        u = corruption_direction(down_proj.weight.shape[0], 0, DEV)
        return solve_update(Kf, Kr, W_R, RHO, DEV, B=corruption_B(u, Kf.double(), 1.0))
    alpha = specificity_alpha(flat_counts(gold, VOCAB), rc)
    flat_gold = torch.tensor([t for gs in gold for t in gs])
    uhat = unit_unembeddings(model)
    if float32_target:
        D = suppression_D(uhat, alpha, flat_gold, beta=1.0)
    else:
        D = -alpha[flat_gold].unsqueeze(0) * uhat[flat_gold].double().T
    return solve_update(Kf, Kr, W_R, RHO, DEV, D=D)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_stream_equals_batch_edit_on_the_union():
    """Statistics-only solve == closed form on the raw keys of all requests."""
    model, reqs = tiny_model(), requests()
    P = stream_over(model, reqs).solve()
    for layer in LAYERS:
        assert rel(P[layer], batch_edit(model, reqs, layer)) < 1e-10
        assert rel(P[layer], batch_edit(model, reqs, layer, float32_target=True)) < 1e-6


def test_every_prefix_of_the_stream_is_exact():
    """After request t the edit is the batch edit on requests 1..t."""
    model, reqs = tiny_model(), requests()
    stream = GROMStream(model, LAYERS, W_R, RHO, device=DEV, batch_size=4)
    ri, rl, rc = retain()
    stream.add_retain(Tok, ri, rl, rc)
    for t, (ids, lps, gold) in enumerate(reqs, start=1):
        stream.absorb(Tok, ids, lps, gold)
        P = stream.solve()
        assert rel(P[LAYERS[-1]], batch_edit(model, reqs[:t], LAYERS[-1])) < 1e-10


def test_order_invariance():
    model, reqs = tiny_model(), requests()
    forward = stream_over(model, reqs).solve()
    backward = stream_over(model, reqs[::-1]).solve()
    for layer in LAYERS:
        assert rel(backward[layer], forward[layer]) < 1e-10


def test_rmu_stream_equals_batch_edit():
    model, reqs = tiny_model(), requests()
    P = stream_over(model, reqs, target="rmu").solve()
    for layer in LAYERS:
        assert rel(P[layer], batch_edit(model, reqs, layer, target="rmu")) < 1e-10


def test_apply_and_reset():
    """`apply` adds strength * P to the original weights; `reset` restores them."""
    model, reqs = tiny_model(), requests()
    stream = stream_over(model, reqs)
    W0 = {L: model.model.layers[L].mlp.down_proj.weight.detach().clone() for L in LAYERS}
    P = stream.solve()
    stream.apply(P, strength=2.0)
    for L in LAYERS:
        W = model.model.layers[L].mlp.down_proj.weight
        assert torch.allclose(W.double(), W0[L].double() + 2.0 * P[L], atol=1e-6)
    stream.reset()
    for L in LAYERS:
        assert torch.equal(model.model.layers[L].mlp.down_proj.weight, W0[L])


def test_norm_budget_scaling():
    """The edit is linear in the strength, so one solve fixes ||P|| to any budget."""
    model, reqs = tiny_model(), requests()
    stream = stream_over(model, reqs)
    P = stream.solve()
    beta = 7.5 / stream.norm(P)
    assert abs(stream.norm({L: beta * p for L, p in P.items()}) - 7.5) < 1e-9


def test_split_evenly():
    assert split_evenly(400, 20) == [(20 * i, 20 * (i + 1)) for i in range(20)]
    assert split_evenly(4, 4) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    parts = split_evenly(10, 4)
    assert [hi - lo for lo, hi in parts] == [3, 3, 2, 2] and parts[-1][1] == 10


def test_text_windows_cap_and_shape():
    """Corpus windows: win+1 tokens each, gold = shifted ids, stop at the key budget."""
    class CharTok:
        def __call__(self, text, **kwargs):
            class Out:
                input_ids = [ord(c) % 50 for c in text]
            return Out()
    ids, lps, gold = text_windows(CharTok(), ["a" * 95, "b" * 95], win=20, max_cols=100)
    assert all(len(w) <= 21 for w in ids) and set(lps) == {1}
    assert all(g == w[1:] for w, g in zip(ids, gold))
    assert sum(len(g) for g in gold) >= 100 and sum(len(g) for g in gold[:-1]) < 100


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} streaming checks passed")
