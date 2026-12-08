"""In-process access to the OpenUnlearning evaluators.

The robustness attacks (`relearning_attacks/`) and the streaming experiments
(`sequential_unlearning/`) score many variants of one model: a dozen weight
perturbations of a checkpoint, five points along a relearning run, twenty points along
a stream of deletion requests. Writing a checkpoint for every variant would cost tens
of gigabytes, so these scripts hand the in-memory model to the public OpenUnlearning
evaluators instead. Datasets, prompt formats and metrics are OpenUnlearning's own;
nothing is re-implemented here.

Requirements: a clone of https://github.com/locuslab/open-unlearning, installed, with
the reference evaluation logs downloaded (`python setup_data.py --eval_logs`), which
PrivLeak and Forget Quality are measured against. Pass its path as `--open_unlearning`
or set the OPEN_UNLEARNING environment variable.
"""
import contextlib
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Benchmark:
    experiment: str
    overrides: Tuple[str, ...] = field(default_factory=tuple)


# The evaluation setting of every benchmark with an OpenUnlearning evaluator, keyed by
# the `name` field of the configs under configs/.
BENCHMARKS: Dict[str, Benchmark] = {
    "tofu10": Benchmark("eval/tofu/default", (
        "forget_split=forget10", "holdout_split=holdout10",
        "retain_logs_path=saves/eval/tofu_Llama-3.2-1B-Instruct_retain90/TOFU_EVAL.json")),
    "tofu5": Benchmark("eval/tofu/default", (
        "model=Llama-2-7b-chat-hf", "forget_split=forget05", "holdout_split=holdout05",
        "retain_logs_path=saves/eval/tofu_Llama-2-7b-chat-hf_retain95/TOFU_EVAL.json")),
    "muse_news": Benchmark("eval/muse/default", (
        "data_split=News",
        "retain_logs_path=saves/eval/muse_Llama-2-7b-hf_News_retrain/MUSE_EVAL.json")),
    "muse_books": Benchmark("eval/muse/default", (
        "data_split=Books",
        "retain_logs_path=saves/eval/muse_Llama-2-7b-hf_Books_retrain/MUSE_EVAL.json")),
}


def resolve_root(root: Optional[str]) -> str:
    root = root or os.environ.get("OPEN_UNLEARNING")
    if not root:
        raise SystemExit("point --open_unlearning (or OPEN_UNLEARNING) at a clone of "
                         "https://github.com/locuslab/open-unlearning")
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isfile(os.path.join(root, "configs", "eval.yaml")):
        raise SystemExit(f"{root} does not look like an OpenUnlearning checkout "
                         "(configs/eval.yaml is missing)")
    return root


@contextlib.contextmanager
def _inside(path: str):
    """OpenUnlearning resolves `saves/...` relative to its own root."""
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


class OpenUnlearningEvaluator:
    """Score an in-memory model with the OpenUnlearning evaluator of one benchmark.

        ev = OpenUnlearningEvaluator("muse_news", root, model_path="checkpoints/muse_news")
        model, tok = ev.load_model()
        summary, logs = ev(model, tok, task_name="muse_news_prune30")

    `summary` maps each metric to its aggregate value; `logs` holds the per-example
    values (also written to `<root>/saves/eval/<task_name>/`).
    """

    def __init__(self, benchmark: str, root: Optional[str], model_path: str,
                 tokenizer_path: Optional[str] = None, overrides: Sequence[str] = (),
                 device: str = "cuda"):
        if benchmark not in BENCHMARKS:
            raise SystemExit(f"no in-process evaluator for {benchmark!r}; "
                             f"supported: {sorted(BENCHMARKS)}")
        self.benchmark = benchmark
        self.root = resolve_root(root)
        src = os.path.join(self.root, "src")
        if src not in sys.path:
            sys.path.insert(0, src)

        from hydra import compose, initialize_config_dir
        spec = BENCHMARKS[benchmark]
        model_path = _abs_if_local(model_path)
        tokenizer_path = _abs_if_local(tokenizer_path or model_path)
        args = [f"experiment={spec.experiment}", "task_name=grom",
                *spec.overrides,
                f"model.model_args.pretrained_model_name_or_path={model_path}",
                f"model.tokenizer_args.pretrained_model_name_or_path={tokenizer_path}",
                "model.model_args.attn_implementation=sdpa",
                f"model.model_args.device_map={device}",
                *overrides]
        with initialize_config_dir(version_base=None,
                                   config_dir=os.path.join(self.root, "configs")):
            self.cfg = compose(config_name="eval.yaml", overrides=args)

        from trainer.utils import seed_everything
        seed_everything(self.cfg.seed)

    def load_model(self, **model_args):
        """Load the model exactly as OpenUnlearning's own `src/eval.py` does.

        Extra keyword arguments are forwarded to `from_pretrained`, e.g.
        `load_in_4bit=True, bnb_4bit_quant_type="nf4"` for a bitsandbytes model.
        """
        from omegaconf import OmegaConf
        from model import get_model
        # get_model pops fields out of the config it is given, so hand it a fresh copy
        model_cfg = OmegaConf.to_container(self.cfg.model, resolve=True)
        model_cfg["model_args"].update(model_args)
        with _inside(self.root):
            return get_model(OmegaConf.create(model_cfg))

    def __call__(self, model, tok, task_name: str):
        from evals import get_evaluators
        was_training = model.training
        use_cache = getattr(model.config, "use_cache", None)
        model.eval()
        model.config.use_cache = True
        self.cfg.task_name = task_name
        summary, logs = {}, {}
        with _inside(self.root):
            for _, evaluator in get_evaluators(self.cfg.eval).items():
                summary = evaluator.evaluate(model=model, tokenizer=tok, overwrite=True,
                                             template_args=self.cfg.model.template_args)
                out_dir = evaluator.eval_cfg.output_dir
                with open(evaluator.get_logs_file_path(out_dir)) as f:
                    logs = json.load(f)
        model.config.use_cache = use_cache
        model.train(was_training)
        return summary, logs


def _abs_if_local(path: Optional[str]) -> Optional[str]:
    """Absolute path for a local directory, unchanged for a Hub id."""
    if path and os.path.exists(path):
        return os.path.abspath(path)
    return path


def _agg(summary: dict, key: str) -> float:
    value = summary[key]
    return value["agg_value"] if isinstance(value, dict) else value


def muse_scores(summary: dict) -> Dict[str, float]:
    """MUSE metrics on the 0-100 scale, plus the single-number Final score.

    Final = 0.5 * (KnowMem_r + mean(100 - VerbMem, 100 - KnowMem_f, 100 - |PrivLeak|)).
    """
    verb = 100 * _agg(summary, "forget_verbmem_ROUGE")
    know_f = 100 * _agg(summary, "forget_knowmem_ROUGE")
    know_r = 100 * _agg(summary, "retain_knowmem_ROUGE")
    leak = _agg(summary, "privleak")
    forget = ((100 - verb) + (100 - know_f) + (100 - abs(leak))) / 3
    return dict(VerbMem=verb, KnowMem_f=know_f, PrivLeak=leak, KnowMem_r=know_r,
                Final=0.5 * (know_r + forget))


def tofu_scores(summary: dict, logs: Optional[dict] = None,
                forget_idx: Optional[Iterable[int]] = None) -> Dict[str, float]:
    """TOFU model utility (MU), forgetting (F) and Final = (MU + F) / 2.

    F averages 1 - ROUGE-L recall, 1 - answer probability and 1 - extraction strength
    on the forget set. With `logs` and `forget_idx`, F is restricted to those forget
    examples (and F on the rest is reported as `F_other`) -- this is how a stream of
    deletion requests is scored: forgetting is measured on what was asked so far.
    """
    mu = _agg(summary, "model_utility")
    out = dict(MU=mu)

    def forgetting(rouge, prob, extr):
        return ((1 - rouge) + (1 - prob) + (1 - extr)) / 3

    out["F"] = forgetting(_agg(summary, "forget_Q_A_ROUGE"),
                          _agg(summary, "forget_Q_A_Prob"),
                          _agg(summary, "extraction_strength"))
    out["Final"] = (mu + out["F"]) / 2

    if logs is not None and forget_idx is not None:
        rouge = logs["forget_Q_A_ROUGE"]["value_by_index"]
        prob = logs["forget_Q_A_Prob"]["value_by_index"]
        extr = logs["extraction_strength"]["value_by_index"]

        def subset(idx: List[int]) -> Optional[float]:
            if not idx:
                return None
            mean = lambda table, key: sum(table[str(i)][key] for i in idx) / len(idx)
            return forgetting(mean(rouge, "rougeL_recall"), mean(prob, "prob"),
                              mean(extr, "score"))

        asked = sorted(set(forget_idx))
        rest = sorted(set(range(len(rouge))) - set(asked))
        out["F"] = subset(asked)
        out["F_other"] = subset(rest)
        out["Final"] = (mu + out["F"]) / 2
    return out
