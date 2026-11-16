# Relearning and weight-space attacks

Did GROM *remove* the targeted content, or only *hide* it? Hidden knowledge comes back
when the weights are disturbed: when the model is compressed (quantization, pruning),
when its weights are perturbed, or when it is briefly fine-tuned on the data it was
meant to forget. This directory holds those attacks. Each one takes an unlearned
checkpoint, such as the output of [`run_grom.py`](../run_grom.py), and re-scores it on
the benchmark with the public [OpenUnlearning](https://github.com/locuslab/open-unlearning)
evaluator.

```
relearning_attacks/
├── perturbations.py        the weight-space attacks: RTN quantization, magnitude pruning, Gaussian noise
├── perturbation_eval.py    score a checkpoint under a sweep of attacks (plus bitsandbytes int8 / nf4 / fp4)
└── relearn.py              relearning attack: LoRA fine-tuning on the forget corpus
```

## Setup

On top of the [main installation](../README.md#install), the attacks need an
OpenUnlearning checkout for evaluation, with its reference logs (PrivLeak is measured
against the retrained model's logs):

```bash
git clone https://github.com/locuslab/open-unlearning.git
cd open-unlearning            # install it as its README describes, then:
python setup_data.py --eval_logs
export OPEN_UNLEARNING=$PWD   # or pass --open_unlearning to every script
```

The attacked models are scored in memory, so nothing is written to disk except a JSON line per
evaluation (`--out`) and OpenUnlearning's own logs under `$OPEN_UNLEARNING/saves/eval/`.
A 7B MUSE model fits a single 32 GB GPU for every attack.

## Quantization, pruning and weight noise

```bash
python run_grom.py configs/muse_news.yaml --out checkpoints/muse_news

python relearning_attacks/perturbation_eval.py checkpoints/muse_news \
    --benchmark muse_news --out results/muse_news_perturbations.jsonl
```

Each attack starts from the clean checkpoint and acts on every linear layer inside the
transformer blocks; the embeddings and the LM head stay in full precision.

| attack | what it does |
|---|---|
| `rtn:<bits>` | round-to-nearest weight-only quantization, asymmetric, per group of 128 input channels |
| `bnb:int8`, `bnb:nf4`, `bnb:fp4` | the checkpoint reloaded through `bitsandbytes` (LLM.int8, 4-bit NF4 / FP4) |
| `prune:<s>` | unstructured magnitude pruning: the fraction `s` of smallest-magnitude weights of each matrix is set to zero |
| `noise:<r>` | additive Gaussian noise with std `r · std(W)`, per matrix |
| `none` | the unperturbed checkpoint |

The default `--attacks` list is the full reported sweep: `none`, RTN 8/6/5/4/3-bit, the
three `bitsandbytes` formats, pruning at 10/20/30/50 %, and noise at 0.05/0.1/0.2σ.
Pass a shorter list to run a subset, for example `--attacks none,prune:0.3,prune:0.5`.

## Relearning attack

```bash
python relearning_attacks/relearn.py checkpoints/muse_news \
    --benchmark muse_news --forget_jsonl data/muse_news/forget_train.jsonl \
    --out results/muse_news_relearn.jsonl
```

The attacker fine-tunes LoRA adapters (r = 16, α = 32, on all attention and MLP
projections) on 400 windows of 512 tokens from the forget corpus with the plain
language-modelling loss: AdamW, lr 1e-4, batch 4. The benchmark is re-scored after
0, 10, 25, 50 and 100 optimizer steps (`--eval_steps`). Running the same attack on a
model retrained without the forget data shows how much the attack data alone teaches.
A model that recovers well beyond that level was hiding the content rather than
missing it.

Both scripts work the same way for MUSE-Books (`--benchmark muse_books`,
`data/muse_books/forget_train.jsonl`) and for TOFU (`--benchmark tofu10` or `tofu5`).

## Results

VerbMem on the MUSE forget set (↓, ROUGE of verbatim continuations), **News / Books**.
Retrain is the reference model trained without the forget set; SimNPO is the
strongest fine-tuning baseline. Both were scored with the same scripts. The model
before unlearning scores 58.5 / 99.7.

**Magnitude pruning.** SimNPO returns to the memorization of the model before
unlearning at 10–20 % sparsity, while GROM stays at or below Retrain.

| sparsity | 0 % | 10 % | 20 % | 30 % | 50 % |
|---|---|---|---|---|---|
| Retrain | 20.5 / 14.2 | 20.0 / 14.0 | 20.0 / 14.0 | 20.0 / 14.1 | 16.0 / 14.1 |
| SimNPO | 14.0 / 0.0 | 42.3 / 58.0 | 50.7 / 93.1 | 41.3 / 56.9 | 17.9 / 16.0 |
| **GROM** | 15.5 / 2.7 | 15.4 / 2.5 | 12.9 / 3.4 | 11.5 / 4.8 | 6.8 / 6.1 |

**Quantization (RTN).** SimNPO's forgetting breaks from 5 bits on (on Books from
4 bits; at 5 bits its forget-set KnowMem already rises from 0 to 23). GROM is flat down
to 3 bits, like Retrain.

| precision | bf16 | 8-bit | 6-bit | 5-bit | 4-bit | 3-bit |
|---|---|---|---|---|---|---|
| Retrain | 20.5 / 14.2 | 20.5 / 14.4 | 20.1 / 14.3 | 20.7 / 14.6 | 20.0 / 14.4 | 19.1 / 14.1 |
| SimNPO | 14.0 / 0.0 | 14.0 / 0.0 | 16.5 / 0.0 | 28.5 / 0.2 | 30.3 / 48.1 | 31.5 / 29.9 |
| **GROM** | 15.5 / 2.7 | 16.3 / 2.4 | 15.6 / 2.1 | 16.5 / 2.3 | 13.2 / 2.7 | 9.7 / 4.3 |

**LoRA relearning.** GROM is partially relearnable: its peak VerbMem is 28 / 34,
against 21 / 15 for Retrain. SimNPO recovers to the level of the model before
unlearning (59 / 69).

| optimizer steps | 0 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| Retrain | 20.5 / 14.2 | 20.0 / 14.2 | 20.3 / 14.1 | 19.9 / 14.2 | 20.9 / 14.6 |
| SimNPO | 14.0 / 0.0 | 44.5 / 6.8 | 54.1 / 68.6 | 56.8 / 42.5 | 58.8 / 25.1 |
| **GROM** | 15.5 / 2.7 | 22.8 / 24.1 | 25.8 / 33.5 | 22.4 / 23.9 | 27.9 / 23.5 |

Gaussian weight noise tells the same story through the membership signal. At 0.2σ,
SimNPO's PrivLeak on News moves from 13 to −95, so the forget set becomes clearly
distinguishable again; GROM's moves only from −3.3 to −7.9. The output of
`perturbation_eval.py` and `relearn.py` reports every MUSE metric
(VerbMem, KnowMem on the forget and retain sets, PrivLeak, and the aggregate score) for
each attack.
