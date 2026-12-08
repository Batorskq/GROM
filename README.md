> **This fork** adds I-GROM, an interval (weight-robust) extension of GROM: exact certificates
> that a GROM edit survives weight perturbations such as int8/int4 quantization, plus the
> experiments run with it (toy make_moons, LLaMA-3.2-1B on TOFU-10%: head-only edits, a margin
> target, per-layer beta). See [`experiments/igrom/README.md`](experiments/igrom/README.md) and
> [`notebooks/wyniki_tofu.ipynb`](notebooks/wyniki_tofu.ipynb). Changes to the original
> package are limited to compatibility fixes (transformers 5, Apple MPS); the original README
> follows unchanged.

<div align="center">

# GROM: Gradient-Free Rapid One-Shot Machine Unlearning

**Unlearn a large language model with a single closed-form weight edit — no gradients,
no fine-tuning, seconds instead of minutes.**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Paweł Batorski<sup>1</sup> · Przemysław Spurek<sup>2,3</sup> · Paul Swoboda<sup>1</sup>

<sup>1</sup>Heinrich Heine University Düsseldorf · <sup>2</sup>Jagiellonian University · <sup>3</sup>IDEAS Research Institute

<img src="assets/teaser.png" width="100%">

</div>

**GROM is fast and Pareto-best.** *Left, top:* on TOFU-10%, GROM (red star) reaches the
top-right corner — strong forgetting and the highest model utility. *Left, bottom:* its
closed-form edit applies in seconds, up to ~180× faster than SimNPO, a gap that widens
on the larger 7–8B corpus benchmarks (single NVIDIA H100). *Right:* GROM replaces
iterative fine-tuning with a single gradient-free closed-form edit `W + P` to one target
layer, erasing the targeted knowledge in one step.

GROM reaches the best forgetting–utility trade-off on TOFU-5%, TOFU-10%, MUSE-News,
MUSE-Books, WMDP and ZsRE, while applying its edit up to ~180× faster than the
strongest gradient-based baseline. Because the update removes the targeted content
from the weights instead of masking it, it also survives the low-bit quantization
attack that restores much of what a fine-tuned model had appeared to forget, as well
as magnitude pruning and weight noise ([robustness attacks](#robustness-attacks)).
And because the closed form depends on the forget data only through running sums,
deletion requests can be processed one at a time
([sequential unlearning](#sequential-unlearning)).

## How it works

<img src="assets/method.png" width="100%">

Unlearning is posed as a ridge-regularized least-squares problem on one weight matrix:
suppress the forget content, leave the retain behaviour untouched, keep the edit small.
It has a unique closed-form solution (Theorem 1 of the paper):

```
P* = (w_f/s) · D · Xf^T · ( (w_r/r)·Xr·Xr^T + (w_f/s)·Xf·Xf^T + mu·I )^-1
W  <- W + P*
```

`Xf` and `Xr` are the per-token inputs ("keys") of the edited matrix on the forget and
retain data, collected by **forward passes only**, and `D` is the unlearning target.
There is no backward pass and no iteration to convergence anywhere in the method. Two
targets cover the benchmarks:

* **`suppress`** (TOFU, MUSE, ZsRE) — logit-lens token suppression. Column `j` is
  `-beta · alpha_j · u_gj`: push the residual stream away from the memorized gold
  token, weighted by a specificity weight `alpha_j` that leaves tokens the retain set
  also needs alone.
* **`rmu`** (WMDP) — representation corruption. Every forget column is `c · u` for one
  fixed random unit vector, with retain keys anchored at zero.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

One 80GB GPU covers every configuration below; TOFU-10% (1B) needs far less. The
closed-form solve runs in float64 on the GPU.

## Run

Each benchmark is one command. The configs under [`configs/`](configs) hold the exact
settings reported in the paper — nothing to tune, no search to re-run.

```bash
# TOFU-5%   (LLaMA-2-7B-Chat)
python run_grom.py configs/tofu5.yaml      --out checkpoints/tofu5

# TOFU-10%  (LLaMA-3.2-1B-Instruct)
python run_grom.py configs/tofu10.yaml     --out checkpoints/tofu10

# MUSE News (LLaMA-2-7B target)
python run_grom.py configs/muse_news.yaml  --out checkpoints/muse_news

# MUSE Books (ICLM-7B target)
python run_grom.py configs/muse_books.yaml --out checkpoints/muse_books

# WMDP-Bio  (Meta-Llama-3-8B-Instruct)
python run_grom.py configs/wmdp.yaml       --out checkpoints/wmdp
```

ZsRE runs inside the ZeroUnlearn fact-editing harness, where the locate-then-edit
baselines are tuned; see [`zsre/README.md`](zsre/README.md) for the drop-in plugin and
the exact command:

```bash
python experiments/evaluate.py --alg_name GROM \
  --model_name Llama-3.2-3B-Instruct --hparams_fname Llama-3.2-3B-Instruct.json \
  --ds_name zsre --ratio_or_num --unlearn_num 50 --retain_num 1000 \
  --edit_layer_nums 0 --seed 1
```

Each command writes an ordinary Hugging Face checkpoint: only the edited `down_proj`
weights differ from the target model, so it loads with a plain
`AutoModelForCausalLM.from_pretrained` and can be handed to any evaluation harness.

## Data

Models and the TOFU splits download automatically through `transformers` and
`datasets`. MUSE and WMDP read plain JSONL corpora — one document per line under a
`"text"` key — which the configs expect at:

```
data/muse_news/forget_train.jsonl    data/muse_news/retain_train.jsonl
data/muse_books/forget_train.jsonl   data/muse_books/retain_train.jsonl
data/wmdp/bio-forget-corpus.jsonl    data/wmdp/wikitext.jsonl
```

These are the corpora shipped with MUSE and with the WMDP release; point elsewhere with
`--set forget_jsonl=/your/path.jsonl`. The WMDP bio forget corpus is access-gated by its
authors and must be requested from them.

## Evaluate

All reported scores come from the public
[OpenUnlearning](https://github.com/locuslab/open-unlearning) pipeline, unmodified.
Point it at the edited checkpoint:

```bash
python src/eval.py --config-name=eval.yaml experiment=eval/tofu/default \
  task_name=tofu10_grom \
  model.model_args.pretrained_model_name_or_path=/path/to/checkpoints/tofu10
```

with `experiment=eval/muse/default` and `experiment=eval/wmdp/bio_l3` for the other
benchmarks. The quantization-robustness numbers use the same evaluation with the
checkpoint loaded in 4-bit NF4 through `bitsandbytes`; the full set of attacks is in
[`relearning_attacks/`](relearning_attacks).

## Choosing the edited layers

The layer band in each config was selected by a logit-lens attribution score
`S_L = F_L − R_L` — how much layer `L` writes the forget gold tokens minus how much it
writes the retain ones. It is a forward-pass diagnostic, so reproducing the choice
costs one pass:

```bash
python scripts/layer_attribution.py configs/tofu10.yaml --k 5
```

It prints the per-layer scores and the best contiguous band of width `k`, alongside the
band recorded in the config. (WMDP is scored by multiple-choice accuracy rather than
generated text, so it follows the established convention of a single mid layer.)

## Auditing a single deletion request

Because `P*` is an explicit function of the forget data, the contribution of one forget
example is exactly recoverable by a rank-`c_i` Woodbury downdate against a single
cached inverse — no re-solve, no retraining (Theorem 2):

```bash
python scripts/deletion_influence.py configs/tofu10.yaml --layer 15 \
  --out influence_tofu10.json
python scripts/plot_influence.py --inp influence_tofu10.json --out influence_tofu10.pdf
```

The script also re-solves the most influential example from scratch as a check that the
downdate is exact.

## Robustness attacks

Knowledge that unlearning only hides comes back when the weights are disturbed.
[`relearning_attacks/`](relearning_attacks) scores an unlearned checkpoint under
round-to-nearest quantization (8 down to 3 bits), `bitsandbytes` int8 / NF4 / FP4,
magnitude pruning, Gaussian weight noise, and a LoRA relearning attack on the forget
corpus:

```bash
python relearning_attacks/perturbation_eval.py checkpoints/muse_news --benchmark muse_news
python relearning_attacks/relearn.py checkpoints/muse_news --benchmark muse_news \
    --forget_jsonl data/muse_news/forget_train.jsonl
```

On MUSE, GROM's forgetting survives quantization down to 3 bits, pruning and weight
noise, as a retrained model's does. A fine-tuning baseline (SimNPO) instead returns to
the memorization of the model before unlearning, from 5-bit quantization or 10–20 %
sparsity onwards. Under LoRA relearning GROM recovers part of the content, but far
less than SimNPO. Results and settings are in
[`relearning_attacks/README.md`](relearning_attacks/README.md).

## Sequential unlearning

Deletion requests arrive one at a time. GROM absorbs each request into statistics of
constant size, discards its raw text, and re-solves the exact edit for all requests
so far in seconds. The model after request *k* equals the GROM edit of requests
1..*k* (with keys taken from the original model), in any order, so utility does not
drift over a long stream:

```bash
python sequential_unlearning/run_stream.py configs/tofu10.yaml --requests 20 \
    --norm_budget 32.06 --out checkpoints/tofu10_stream
```

Over 20 one-author requests on TOFU-10%, GROM's model utility stays at the level of a
retrained model (0.59–0.60), and its Final score goes from 0.76 to 0.72. Chained NPO
falls from 0.69 to 0.51 over the same stream. See
[`sequential_unlearning/README.md`](sequential_unlearning/README.md).

## Repository layout

```
grom/
├── run_grom.py             one entry point: a config in, an unlearned checkpoint out
├── configs/                the reported setting for each benchmark
├── grom/
│   ├── solver.py           the closed form (Theorem 1)
│   ├── targets.py          suppression and corruption targets, specificity weight
│   ├── keys.py             forward-pass key collection
│   ├── data.py             TOFU pairs, chat templates, corpus windows
│   ├── edit.py             per-layer edit loop
│   └── evaluation.py       in-process OpenUnlearning evaluation (attacks, streams)
├── scripts/
│   ├── layer_attribution.py    logit-lens layer selection
│   ├── deletion_influence.py   exact per-example influence (Theorem 2)
│   └── plot_influence.py       the influence figure of the paper
├── relearning_attacks/
│   ├── perturbations.py        RTN quantization, magnitude pruning, weight noise
│   ├── perturbation_eval.py    a checkpoint scored under a sweep of attacks
│   └── relearn.py              LoRA relearning attack on the forget corpus
├── sequential_unlearning/
│   ├── streaming.py            sufficient statistics and the exact streaming solve
│   └── run_stream.py           deletion requests processed one at a time
├── zsre/                   drop-in plugin for the ZeroUnlearn harness
└── tests/                  CPU-only checks of the closed form, the streaming solve,
                            the attacks and the configs
```

