"""Sleeps on question and answer dreams of each kept message instead of its raw text, beside the declarative and prompt memory rows."""

import argparse
import json
import statistics
from functools import partial
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from synaptic_gate.dream import DreamSet, cached_dreams, generate_dreams, training_items
from synaptic_gate.evaluation import warm_up
from synaptic_gate.gates import BufferSelector, SalienceTopKSelector, SurpriseSalienceTopKSelector, SurpriseTopKSelector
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
    Condition,
    EvalSets,
    RunResult,
    build_condition,
    cached_run,
    locked_recipe,
    results_dir,
    run_condition,
    score_messages,
)

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 42)
DREAM_SUFFIX: str = "_dream"
DECLARATIVE_NAME: str = "adversarial_multiseed.json"
IN_CONTEXT_NAME: str = "in_context_baseline.json"
IN_CONTEXT_ROWS: tuple[str, ...] = ("in_context_all_100", "in_context_top15_two_stage")


def build_conditions(
    stream: list[StreamMessage],
    surprise_of: dict[str, float],
    salience_of: dict[str, float],
) -> list[Condition]:
    selectors: list[BufferSelector] = [
        SurpriseTopKSelector(surprise_of.__getitem__),
        SalienceTopKSelector(salience_of.__getitem__),
        SurpriseSalienceTopKSelector(surprise_of.__getitem__, salience_of.__getitem__),
    ]
    conditions = [build_condition(selector.name + DREAM_SUFFIX, selector.select(stream), ADV_CATEGORIES) for selector in selectors]
    signal = [message for message in stream if message.category == "signal"]
    return [*conditions, build_condition("signal_only_oracle" + DREAM_SUFFIX, signal, ADV_CATEGORIES)]


def summarise(runs: list[RunResult]) -> dict[str, float]:
    return {
        "onb_keyword_loss": statistics.mean(statistics.mean(item.keyword_loss for item in run.onboarding) for run in runs),
        "onb_answer_loss": statistics.mean(statistics.mean(item.answer_loss for item in run.onboarding) for run in runs),
        "onb_all": statistics.mean(sum(item.passed for item in run.onboarding) for run in runs),
        "general_iq": statistics.mean(sum(run.general.values()) for run in runs),
    }


def declarative_rows(
    path: Path,
    seeds: list[int],
) -> dict[str, list[RunResult]]:
    """The saved declarative sleep runs of the same model and the same seeds, empty when none were saved."""
    if not path.exists():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))["runs"]
    rows: dict[str, list[RunResult]] = {}
    for seed in seeds:
        for method, run in saved.get(str(seed), {}).items():
            rows.setdefault(method, []).append(RunResult.model_validate(run))
    return {method: runs for method, runs in rows.items() if len(runs) == len(seeds)}


def print_comparison(
    dream_runs: dict[str, list[RunResult]],
    declarative: dict[str, list[RunResult]],
    in_context_path: Path,
    dream_items: dict[str, int],
    seeds: list[int],
) -> None:
    header = (
        f"{'method':<34}{'buffer_items':>14}{'onb_keyword_loss':>18}{'onb_answer_loss':>17}{'onb_all /20':>13}{'general /15':>13}"
    )
    print(f"\nDreaming vs declarative sleep vs MEMORY.md (sleep rows average seeds {', '.join(map(str, seeds))})")
    print(header + "\n" + "-" * len(header))

    def row(label: str, items: Any, values: dict[str, float]) -> None:
        print(
            f"{label:<34}{items!s:>14}{values['onb_keyword_loss']:>18.3f}{values['onb_answer_loss']:>17.3f}"
            f"{values['onb_all']:>13.1f}{values['general_iq']:>13.1f}"
        )

    for method, runs in dream_runs.items():
        base_method = method.removesuffix(DREAM_SUFFIX)
        if base_method in declarative:
            declared = declarative[base_method]
            row(f"{base_method} (declarative)", len(declared[0].condition.buffer_ids), summarise(declared))
        row(method, dream_items[method], summarise(runs))
    if in_context_path.exists():
        for run in json.loads(in_context_path.read_text(encoding="utf-8"))["runs"]:
            if run["method"] in IN_CONTEXT_ROWS:
                row(
                    run["method"],
                    run["notes"],
                    {
                        "onb_keyword_loss": statistics.mean(item["keyword_loss"] for item in run["onboarding"]),
                        "onb_answer_loss": statistics.mean(item["answer_loss"] for item in run["onboarding"]),
                        "onb_all": sum(item["passed"] for item in run["onboarding"]),
                        "general_iq": sum(run["general"].values()),
                    },
                )


def save_summary(
    path: Path,
    model_id: str,
    seeds: list[int],
    dreams: dict[str, DreamSet],
    runs: dict[int, dict[str, RunResult]],
) -> None:
    payload = {
        "model": model_id,
        "seeds": seeds,
        "recipes": {str(seed): locked_recipe(model_id, seed).model_dump() for seed in seeds},
        "fallbacks": sorted(message_id for message_id, dream_set in dreams.items() if not dream_set.pairs),
        "runs": {str(seed): {method: run.model_dump() for method, run in by_method.items()} for seed, by_method in runs.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(path.name + ".partial")
    partial_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    partial_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face chat model id, org/name")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="seeds for the LoRA and schedule")
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so dreaming sleep cannot run on the GPU")
    args = parse_args()
    model_id: str = args.model
    seeds: list[int] = list(dict.fromkeys(args.seeds))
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
    scores = {score.id: score for score in score_messages(base_model, tokenizer, stream)}
    surprise_of = {message.text: scores[message.id].surprise for message in stream}
    salience_of = {message.text: scores[message.id].salience for message in stream}
    conditions = build_conditions(stream, surprise_of, salience_of)

    # Dreams come from the frozen base before any LoRA exists, so every seed trains on the same ones.
    kept_ids = {message_id for condition in conditions for message_id in condition.buffer_ids}
    kept = [message for message in stream if message.id in kept_ids]
    print(f"\nDreaming about the {len(kept)} messages any condition keeps", flush=True)
    dreams = cached_dreams(output_dir / "dreams_cache.json", model_id, kept, partial(generate_dreams, base_model, tokenizer))
    items_by_method = {
        condition.method: training_items([dreams[message_id] for message_id in condition.buffer_ids])
        for condition in conditions
    }

    runs: dict[int, dict[str, RunResult]] = {}
    summary_path = output_dir / "dreaming_multiseed.json"
    for seed in seeds:
        runs[seed] = {}
        for condition in conditions:
            runs[seed][condition.method] = cached_run(
                output_dir / "dreaming_runs" / f"seed{seed}_{condition.method}.json",
                condition.method,
                seed,
                partial(
                    run_condition,
                    condition,
                    base_model,
                    tokenizer,
                    stream,
                    anchors,
                    evals,
                    seed,
                    items_by_method[condition.method],
                ),
            )
            save_summary(summary_path, model_id, seeds, dreams, runs)
    print(f"\nRaw results written to {summary_path}")

    dream_runs = {condition.method: [runs[seed][condition.method] for seed in seeds] for condition in conditions}
    print_comparison(
        dream_runs,
        declarative_rows(output_dir / DECLARATIVE_NAME, seeds),
        output_dir / IN_CONTEXT_NAME,
        {method: len(items) for method, items in items_by_method.items()},
        seeds,
    )


if __name__ == "__main__":
    main()
