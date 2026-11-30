"""Runs the six adversarial methods over seeds 0, 1 and 42 for one model and reports mean and std beside the prompt memory baselines."""

import argparse
import json
import statistics
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Optional

import torch
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import warm_up
from synaptic_gate.gates import (
    BufferSelector,
    RandomTopKSelector,
    SalienceTopKSelector,
    SurpriseSalienceTopKSelector,
    SurpriseTopKSelector,
)
from synaptic_gate.records import (
    AnchorExample,
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)
from synaptic_gate.showdown import (
    ADV_CATEGORIES,
    DEFAULT_MODEL_ID,
    SEED,
    Condition,
    EvalSets,
    RunResult,
    build_condition,
    build_model_profile,
    cached_run,
    load_reused_runs,
    locked_recipe,
    results_dir,
    run_condition,
    score_messages,
)

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
DEFAULT_RESULTS_DIR: Path = ROOT_DIR / "results"
# Seed 42 rows of the default model were saved by the earlier showdowns and are reused rather than rerun.
ADVERSARIAL_RESULTS: Path = DEFAULT_RESULTS_DIR / "adversarial_showdown.json"
GATING_RESULTS: Path = DEFAULT_RESULTS_DIR / "gating_showdown.json"
IN_CONTEXT_NAME: str = "in_context_baseline.json"
RESULTS_NAME: str = "adversarial_multiseed.json"
RUN_CACHE_NAME: str = "adversarial_multiseed_runs"
ALL_SEEDS: tuple[int, ...] = (0, 1, SEED)
SELECTOR_METHODS: tuple[str, ...] = ("random_top_k", "surprise_top_k", "salience_top_k", "surprise_salience_top_k")
METHODS: tuple[str, ...] = ("anchors_only_control", *SELECTOR_METHODS, "signal_only_oracle")
SLEEP_ROWS_FOR_TRADEOFF: tuple[str, ...] = ("surprise_salience_top_k", "signal_only_oracle")
IN_CONTEXT_ROWS: tuple[str, ...] = ("no_memory", "in_context_all_100", "in_context_top15_two_stage")


class Spread(BaseModel):
    mean: float
    std: float

    def show(self, digits: int) -> str:
        return f"{self.mean:.{digits}f} ± {self.std:.{digits}f}"


METRICS: dict[str, Callable[[RunResult], float]] = {
    "sig_kept": lambda run: float(run.condition.kept.get("signal", 0)),
    "onb_answer_loss": lambda run: statistics.mean(item.answer_loss for item in run.onboarding),
    "onb_keyword_loss": lambda run: statistics.mean(item.keyword_loss for item in run.onboarding),
    "onb_all": lambda run: float(sum(item.passed for item in run.onboarding)),
    "general_iq": lambda run: float(sum(run.general.values())),
}


def build_selectors(
    seed: int,
    surprise_of: dict[str, float],
    salience_of: dict[str, float],
) -> list[BufferSelector]:
    return [
        RandomTopKSelector(seed=seed),
        SurpriseTopKSelector(surprise_of.__getitem__),
        SalienceTopKSelector(salience_of.__getitem__),
        SurpriseSalienceTopKSelector(surprise_of.__getitem__, salience_of.__getitem__),
    ]


def conditions_for(
    seed: int,
    stream: list[StreamMessage],
    surprise_of: dict[str, float],
    salience_of: dict[str, float],
) -> list[Condition]:
    selected = [
        build_condition(selector.name, selector.select(stream), ADV_CATEGORIES)
        for selector in build_selectors(seed, surprise_of, salience_of)
    ]
    oracle = build_condition("signal_only_oracle", [message for message in stream if message.category == "signal"], ADV_CATEGORIES)
    return [build_condition("anchors_only_control", [], ADV_CATEGORIES), *selected, oracle]


def reused_seed_42(seed_42_conditions: list[Condition]) -> dict[str, RunResult]:
    """The default model's seed 42 rows, refused unless their recipe and their selector buffers match this run."""
    recipe = locked_recipe(DEFAULT_MODEL_ID, SEED)
    runs = {
        **load_reused_runs(ADVERSARIAL_RESULTS, recipe, SELECTOR_METHODS),
        **load_reused_runs(GATING_RESULTS, recipe, ("anchors_only_control", "signal_only_oracle")),
    }
    for condition in seed_42_conditions:
        if condition.method in SELECTOR_METHODS and runs[condition.method].condition.buffer_ids != condition.buffer_ids:
            raise ValueError(f"The saved seed 42 {condition.method} buffer differs from today's pick, so it cannot be reused")
    return runs


def run_all_seeds(
    model_id: str,
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    stream: list[StreamMessage],
    anchors: list[AnchorExample],
    evals: EvalSets,
    surprise_of: dict[str, float],
    salience_of: dict[str, float],
    cache_dir: Path,
) -> dict[int, dict[str, RunResult]]:
    runs: dict[int, dict[str, RunResult]] = {}
    fresh_seeds = ALL_SEEDS
    if model_id == DEFAULT_MODEL_ID:
        # Checked before any training, so a mismatch fails in seconds rather than after the fresh runs.
        runs[SEED] = reused_seed_42(conditions_for(SEED, stream, surprise_of, salience_of))
        fresh_seeds = tuple(seed for seed in ALL_SEEDS if seed != SEED)
    for seed in fresh_seeds:
        runs[seed] = {
            condition.method: cached_run(
                cache_dir / f"seed{seed}_{condition.method}.json",
                condition.method,
                seed,
                partial(run_condition, condition, base_model, tokenizer, stream, anchors, evals, seed),
            )
            for condition in conditions_for(seed, stream, surprise_of, salience_of)
        }
    return runs


def aggregate(runs: dict[int, dict[str, RunResult]]) -> dict[str, dict[str, Spread]]:
    table: dict[str, dict[str, Spread]] = {}
    for method in METHODS:
        table[method] = {}
        for name, metric in METRICS.items():
            values = [metric(runs[seed][method]) for seed in ALL_SEEDS]
            table[method][name] = Spread(mean=statistics.mean(values), std=statistics.stdev(values))
    return table


def print_table_a(table: dict[str, dict[str, Spread]]) -> None:
    header = (
        f"{'method':<26}{'sig_kept':>14}{'onb_answer_loss':>18}{'onb_keyword_loss':>18}{'onb_all':>14}{'general_iq':>14}"
    )
    print(f"\nTable A: 3-Seed Adversarial Sleep Results (mean ± std over seeds {', '.join(map(str, ALL_SEEDS))})")
    print(header + "\n" + "-" * len(header))
    for method, metrics in table.items():
        print(
            f"{method:<26}{metrics['sig_kept'].show(1):>14}{metrics['onb_answer_loss'].show(3):>18}"
            f"{metrics['onb_keyword_loss'].show(3):>18}{metrics['onb_all'].show(1):>14}{metrics['general_iq'].show(1):>14}"
        )


def mean_of_recorded(values: list[Optional[float]]) -> Optional[float]:
    """The mean over the seeds that recorded a timing, since runs saved before timing existed hold none."""
    recorded = [value for value in values if value is not None]
    return statistics.mean(recorded) if recorded else None


def show_ms(value: Optional[float]) -> str:
    return f"{value:.0f}" if value is not None else "-"


def print_table_b(
    table: dict[str, dict[str, Spread]],
    runs: dict[int, dict[str, RunResult]],
    in_context_path: Path,
) -> None:
    if not in_context_path.exists():
        raise FileNotFoundError(f"Table B needs {in_context_path}, so run scripts/run_in_context_baseline.py first")
    in_context = {run["method"]: run for run in json.loads(in_context_path.read_text(encoding="utf-8"))["runs"]}
    header = (
        f"{'method':<36}{'accuracy /20':>14}{'keyword_loss':>16}{'general /15':>14}{'extra_tokens':>14}"
        f"{'prefill_ms':>12}{'ms_per_token':>14}{'latency_ms':>12}"
    )
    print("\nTable B: Sleep-LoRA vs. MEMORY.md Trade-off (sleep rows are 3-seed means, timings over the seeds that recorded them)")
    print(header + "\n" + "-" * len(header))
    for method in IN_CONTEXT_ROWS:
        run = in_context[method]
        keyword = statistics.mean(item["keyword_loss"] for item in run["onboarding"])
        accuracy = sum(item["passed"] for item in run["onboarding"])
        print(
            f"{method:<36}{accuracy:>14}{keyword:>16.3f}{sum(run['general'].values()):>14}"
            f"{run['extra_prompt_tokens']:>14.0f}{show_ms(run.get('prefill_ms')):>12}"
            f"{show_ms(run.get('ms_per_token')):>14}{show_ms(run['latency_ms']):>12}"
        )
    for method in SLEEP_ROWS_FOR_TRADEOFF:
        seeds = [runs[seed][method] for seed in ALL_SEEDS]
        metrics = table[method]
        print(
            f"{'sleep_' + method:<36}{metrics['onb_all'].mean:>14.1f}{metrics['onb_keyword_loss'].mean:>16.3f}"
            f"{metrics['general_iq'].mean:>14.1f}{0:>14}"
            f"{show_ms(mean_of_recorded([run.prefill_ms for run in seeds])):>12}"
            f"{show_ms(mean_of_recorded([run.ms_per_token for run in seeds])):>14}"
            f"{show_ms(mean_of_recorded([run.latency_ms for run in seeds])):>12}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face chat model id, org/name")
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so the sleep runs cannot run on the GPU")
    model_id: str = parse_args().model
    output_dir = results_dir(ROOT_DIR, model_id)

    stream = read_jsonl(DATA_DIR / "stream_adversarial.jsonl", StreamMessage)
    anchors = read_jsonl(DATA_DIR / "sleep_anchors.jsonl", AnchorExample)
    evals = EvalSets(
        onboarding=read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion),
        general=read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
    warm_up(base_model, tokenizer)

    print(f"Scoring the adversarial stream on the frozen base of {model_id}", flush=True)
    scores = score_messages(base_model, tokenizer, stream)
    profile = build_model_profile(model_id, base_model, tokenizer, stream, scores, evals.general)
    print(f"  base general {profile.general_iq}/15, salience AUROC {profile.aurocs['salience']}", flush=True)
    by_id = {score.id: score for score in scores}
    surprise_of = {message.text: by_id[message.id].surprise for message in stream}
    salience_of = {message.text: by_id[message.id].salience for message in stream}

    runs = run_all_seeds(
        model_id, base_model, tokenizer, stream, anchors, evals, surprise_of, salience_of, output_dir / RUN_CACHE_NAME
    )
    table = aggregate(runs)
    results_path = output_dir / RESULTS_NAME
    results_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model_id,
        "profile": profile.model_dump(),
        "recipes": {str(seed): locked_recipe(model_id, seed).model_dump() for seed in ALL_SEEDS},
        "aggregate": {method: {name: spread.model_dump() for name, spread in metrics.items()} for method, metrics in table.items()},
        "runs": {str(seed): {method: run.model_dump() for method, run in by_method.items()} for seed, by_method in runs.items()},
    }
    results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nRaw results written to {results_path}")
    print_table_a(table)
    print_table_b(table, runs, output_dir / IN_CONTEXT_NAME)


if __name__ == "__main__":
    main()
