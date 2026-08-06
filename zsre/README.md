# GROM on ZsRE

ZsRE is the one benchmark we run *outside* our own harness. It is a few-shot factual
unlearning benchmark on which the locate-then-edit baselines (ROME, MEMIT, AlphaEdit,
ZeroUnlearn) are tuned, so we evaluate GROM inside the harness those baselines ship
with, unmodified, rather than porting the benchmark to this repository.

This directory therefore holds a **drop-in method plugin**, not a runnable script.

```
zsre/
├── GROM/                          -> copy into <ZeroUnlearn>/GROM/
│   ├── GROM_main.py               closed-form edit against the harness API
│   ├── GROM_hparams.py            hyperparameter dataclass
│   └── __init__.py
└── hparams/                       -> copy into <ZeroUnlearn>/hparams/GROM/
    ├── Llama-3.2-3B-Instruct.json
    └── Llama-3.1-8B-Instruct.json
```

## Setup

1. Clone the ZeroUnlearn repository and follow its own installation and data
   instructions (it downloads the ZsRE split and the two target models).
2. Copy this directory's two folders into the clone:

```bash
ZU=/path/to/ZeroUnlearn
cp -r GROM        $ZU/GROM
mkdir -p          $ZU/hparams/GROM
cp    hparams/*   $ZU/hparams/GROM/
```

3. Register the method in the harness' algorithm table (`experiments/evaluate.py`),
   next to the editors it already lists:

```python
from GROM import GROMHyperParams, apply_GROM_to_model
ALG_DICT["GROM"] = (GROMHyperParams, apply_GROM_to_model)
```

## Run the reported configuration

Fifty unlearned facts, a disjoint retain set of a thousand facts, averaged over ten
seeds — the protocol of the harness itself:

```bash
cd $ZU
for SEED in 1 2 3 4 5 6 7 8 9 10; do
  python experiments/evaluate.py \
    --alg_name GROM \
    --model_name Llama-3.2-3B-Instruct \
    --hparams_fname Llama-3.2-3B-Instruct.json \
    --ds_name zsre --ratio_or_num --unlearn_num 50 --retain_num 1000 \
    --edit_layer_nums 0 --seed $SEED
done
```

Swap in `Llama-3.1-8B-Instruct` (name and hparams file) for the larger model. The
harness reports Efficacy and Generalization (lower is better: the edited model should
no longer produce the original answer, on the request prompt and on paraphrases) and
Specificity (higher is better: neighbourhood prompts must be untouched).

## The configuration, and why it differs from the other benchmarks

| | Llama-3.2-3B-Instruct | Llama-3.1-8B-Instruct |
| --- | --- | --- |
| edited matrix | LM head | LM head |
| `beta_head` | 20 | 20 |
| `beta_mlp` | 0 | 0 |
| `w_r` | 30 | 30 |
| `rho` | 0.03 | 0.03 |
| key position | `subject_last` | `subject_last` |

Two differences from TOFU/MUSE/WMDP, both dictated by the fact-editing setting:

* **Head-only.** `beta_mlp` is zero, so the MLP updates are exactly zero and only the
  untied LM head is edited. The `layers` list is kept in the config purely for
  compatibility with the shared harness.
* **`subject_last` keys.** One key is collected at the final subject token, the
  ROME/MEMIT/ZeroUnlearn convention, rather than at every answer token. Neighbourhood
  prompts here share both the relation and the gold answer with the forget fact and
  differ only in the subject, so this is the feature space in which locality can be
  preserved at all.

`GROM_main.py` is the same closed form as [`grom/solver.py`](../grom/solver.py) — the
identical ridge system, target and specificity weight — expressed against the harness'
own model/request API.
