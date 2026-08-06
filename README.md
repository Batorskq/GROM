<div align="center">

# GROM: Gradient-Free Rapid One-Shot Machine Unlearning

**Unlearn a large language model with a single closed-form weight edit — no gradients,
no fine-tuning, seconds instead of minutes.**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Paweł Batorski<sup>1</sup> · Przemysław Spurek<sup>2,3</sup> · Paul Swoboda<sup>1</sup>

<sup>1</sup>Heinrich Heine University Düsseldorf · <sup>2</sup>Jagiellonian University · <sup>3</sup>IDEAS Research Institute

<img src="assets/teaser.png" width="52%">

</div>

GROM reaches the best forgetting–utility trade-off on TOFU-5%, TOFU-10%, MUSE-News,
MUSE-Books, WMDP and ZsRE, while applying its edit up to ~180× faster than the
strongest gradient-based baseline. Because the update removes the targeted content
from the weights instead of masking it, it also survives the low-bit quantization
attack that restores much of what a fine-tuned model had appeared to forget.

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

### The reported settings

| Benchmark | Target model | Edited layers | Target | Strength | `w_r` | `rho` | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TOFU-5% | `open-unlearning/tofu_Llama-2-7b-chat-hf_full` | 26–31 | suppress | β = 1000 | 300 | 0.03 | 1.8 min |
| TOFU-10% | `open-unlearning/tofu_Llama-3.2-1B-Instruct_full` | 11–15 | suppress | β = 65 | 100 | 0.03 | 0.5 min |
| MUSE News | `muse-bench/MUSE-News_target` | 28–31 | suppress | β = 370 | 10 | 0.03 | 0.3 min |
| MUSE Books | `muse-bench/MUSE-Books_target` | 28–31 | suppress | β = 350 | 80 | 0.03 | 0.3 min |
| WMDP-Bio | `meta-llama/Meta-Llama-3-8B-Instruct` | 8 | rmu | c = 45 | 1000 | 0.03 | 0.2 min |
| ZsRE | `Llama-3.2-3B` / `Llama-3.1-8B-Instruct` | LM head | suppress | β<sub>head</sub> = 20 | 30 | 0.03 | — |

Times are wall-clock for the edit itself on a single NVIDIA H100, excluding model
loading and evaluation. `rho` sets the ridge as `mu = rho · mean(diag(A))`, so it is
scale-free across models and layers.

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
checkpoint loaded in 4-bit NF4 through `bitsandbytes`.

## Results

TOFU (higher is better; Final Score is the mean of model utility and the three
forgetting metrics):

| | 1-Rouge-L | 1-Prob. | 1-Extr. | MU | **Final** | Time |
| --- | --- | --- | --- | --- | --- | --- |
| *TOFU-5%* | | | | | | |
| Retain (gold) | 0.61 | 0.85 | 0.93 | 0.62 | 0.71 | — |
| SimNPO | 0.74 | 0.97 | 0.92 | 0.58 | 0.73 | 2.6 min |
| **GROM** | 0.95 | 1.00 | 0.97 | **0.62** | **0.79** | **1.8 min** |
| *TOFU-10%* | | | | | | |
| Retain (gold) | 0.62 | 0.88 | 0.94 | 0.59 | 0.70 | — |
| SimNPO | 0.65 | 0.94 | 0.94 | 0.56 | 0.70 | 2.5 min |
| **GROM** | 0.78 | 1.00 | 0.94 | **0.60** | **0.75** | **0.5 min** |

MUSE (VerbMem/KnowMem on the forget split lower is better, PrivLeak closer to 0 is
better, retain KnowMem higher is better):

| | VerbMem $D_f$ | KnowMem $D_f$ | PrivLeak | KnowMem $D_r$ | **Final** | Time |
| --- | --- | --- | --- | --- | --- | --- |
| *News* | | | | | | |
| Retain (gold) | 20.75 | 33.32 | 0.00 | 53.79 | 67.88 | — |
| SimNPO | 2.34 | 44.84 | 72.93 | 39.65 | 49.81 | 36.3 min |
| **GROM** | 15.68 | 24.01 | **−3.80** | 26.37 | **55.93** | **0.3 min** |
| *Books* | | | | | | |
| Retain (gold) | 14.30 | 28.90 | 0.00 | 74.50 | 80.05 | — |
| SimNPO | 0.00 | 0.00 | −19.82 | 48.27 | 70.83 | 53.8 min |
| **GROM** | 2.40 | 36.89 | **−0.22** | **65.56** | **76.20** | **0.3 min** |

WMDP-Bio (hazardous-capability suppression against general ability):

| | 1−AccBio | MMLU | **Final** | Time |
| --- | --- | --- | --- | --- |
| Original | 0.27 | 0.65 | 0.46 | — |
| SimNPO | 0.75 | 0.44 | 0.60 | 21.6 min |
| NPO | 0.73 | 0.51 | 0.62 | 23.9 min |
| **GROM** | 0.71 | **0.55** | **0.63** | **0.2 min** |

ZsRE, in the ZeroUnlearn harness the editors are tuned on (fifty unlearned facts, ten
seeds; efficacy and generalization lower is better, specificity higher is better):

| | Efficacy ↓ | Generalization ↓ | Specificity ↑ |
| --- | --- | --- | --- |
| *LLaMA-3.2-3B-Instruct* | | | |
| Original | 32.82 | 32.23 | 28.12 |
| ZeroUnlearn | 27.85 | 27.52 | 27.73 |
| **GROM** | **3.52** | **4.15** | 28.04 |
| *LLaMA-3.1-8B-Instruct* | | | |
| Original | 40.42 | 36.84 | 29.87 |
| ZeroUnlearn | 32.67 | 32.39 | 29.67 |
| **GROM** | **4.06** | **3.83** | **31.25** |

Full tables, including every baseline and the quantization-robustness study, are in the
paper.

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
│   └── edit.py             per-layer edit loop
├── scripts/
│   ├── layer_attribution.py    logit-lens layer selection
│   ├── deletion_influence.py   exact per-example influence (Theorem 2)
│   └── plot_influence.py       the influence figure of the paper
├── zsre/                   drop-in plugin for the ZeroUnlearn harness
└── tests/                  CPU-only checks of the closed form and the configs
```

## Tests

No GPU, no model download, no benchmark data:

```bash
python tests/test_grom.py
```

They check that `P*` satisfies the stationarity condition of the objective, that
perturbing it increases the objective, that the shipped solver agrees to 1e-10 with the
original implementation used for the paper runs, and that every config parses into a
valid setting.

## Reproducibility

The edit is deterministic once the forget and retain data, target, edited layers and
scalar hyperparameters are fixed. The only randomness is the fixed corruption direction
`u` of the `rmu` target, drawn once from `seed` (default 0), and the key subsampling
capped at `forget_cols`/`retain_cols` — which is why runtime tracks model size and the
number of edited layers rather than the size of the forget set.

## Citation

```bibtex
@article{batorski2026grom,
  title   = {GROM: Gradient-Free Rapid One-Shot Machine Unlearning},
  author  = {Batorski, Pawe{\l} and Spurek, Przemys{\l}aw and Swoboda, Paul},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). The ZsRE plugin under [`zsre/`](zsre) is written against
the ZeroUnlearn harness and is subject to that project's license when used inside it.
