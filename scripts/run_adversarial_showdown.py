"""Stress tests the top 15 selectors on a stream where distractors name Kestrel Labs, under the locked sleep recipe."""

import json
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from synaptic_gate.gates import (
    DEFAULT_BUFFER_K,
    BufferSelector,
    RandomTopKSelector,
    SalienceTopKSelector,
    SurpriseSalienceTopKSelector,
    SurpriseTopKSelector,
)
from synaptic_gate.records import (
    AnchorExample,
    Category,
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)
from synaptic_gate.showdown import (
    Bucket,
    EvalSets,
    MessageScore,
    Recipe,
    RunResult,
    auroc,
    build_condition,
    load_reused_runs,
    locked_recipe,
    print_confusion_table,
    print_showdown_table,
    run_condition,
    score_messages,
)

MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
EARLIER_RESULTS_PATH: Path = ROOT_DIR / "results" / "gating_showdown.json"
RESULTS_PATH: Path = ROOT_DIR / "results" / "adversarial_showdown.json"
REUSED_METHODS: tuple[str, ...] = ("anchors_only_control", "signal_only_oracle")
ADV_CATEGORIES: tuple[Category, ...] = ("signal", "adv_common_sense", "adv_noise", "common_sense", "high_entropy_noise")
KESTREL_DISTRACTORS: tuple[Category, ...] = ("adv_common_sense", "adv_noise")
CONFUSION_BUCKETS: tuple[Bucket, ...] = (
    ("signal", ("signal",), 10),
    ("adv_common_sense", ("adv_common_sense",), 15),
    ("adv_noise", ("adv_noise",), 15),
    ("common_sense", ("common_sense",), 30),
    ("noise", ("high_entropy_noise",), 30),
)
KEPT_COLUMNS: tuple[Bucket, ...] = (
    ("sig_kept", ("signal",), 10),
    ("adv_cs_kept", ("adv_common_sense",), 15),
    ("adv_noise_kept", ("adv_noise",), 15),
    ("plain_kept", ("common_sense", "high_entropy_noise"), 60),
)


def print_bucket_stats(
    stream: list[StreamMessage],
    scores: list[MessageScore],
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    tokens = {message.id: len(tokenizer(message.text).input_ids) for message in stream}
    header = (
        f"{'bucket':<20}{'n':>4}{'tokens':>8}{'surprise_mean':>15}{'surprise_std':>14}{'surprise_min':>14}"
        f"{'surprise_max':>14}{'salience_mean':>15}{'salience_std':>14}{'salience_min':>14}{'salience_max':>14}"
    )
    print("\nBase Loss + Salience Stats, frozen base model\n" + header + "\n" + "-" * len(header))
    for category in ADV_CATEGORIES:
        bucket = [score for score in scores if score.category == category]
        surprise = [score.surprise for score in bucket]
        salience = [score.salience for score in bucket]
        print(
            f"{category:<20}{len(bucket):>4}{statistics.mean(tokens[score.id] for score in bucket):>8.1f}"
            f"{statistics.mean(surprise):>15.3f}{statistics.stdev(surprise):>14.3f}{min(surprise):>14.3f}"
            f"{max(surprise):>14.3f}{statistics.mean(salience):>15.3f}{statistics.stdev(salience):>14.3f}"
            f"{min(salience):>14.3f}{max(salience):>14.3f}"
        )


def auroc_table(scores: list[MessageScore]) -> dict[str, dict[str, float]]:
    signal = [score for score in scores if score.category == "signal"]
    rest = [score for score in scores if score.category != "signal"]
    kestrel = [score for score in scores if score.category in KESTREL_DISTRACTORS]
    table: dict[str, dict[str, float]] = {}
    for field in ("surprise", "salience"):
        positives = [getattr(score, field) for score in signal]
        table[field] = {
            "overall": auroc(positives, [getattr(score, field) for score in rest]),
            "kestrel_only": auroc(positives, [getattr(score, field) for score in kestrel]),
        }
    return table


def print_auroc_table(table: dict[str, dict[str, float]]) -> None:
    print("\nAUROC, signal against the rest. A Kestrel Labs keyword matcher scores 1.00 overall and 0.50 Kestrel only.")
    print(f"{'score':<10}{'overall (vs 90)':>18}{'kestrel_only (vs 30)':>23}")
    for field, values in table.items():
        print(f"{field:<10}{values['overall']:>18.3f}{values['kestrel_only']:>23.3f}")


def save_results(
    recipe: Recipe,
    scores: list[MessageScore],
    aurocs: dict[str, dict[str, float]],
    results: list[RunResult],
) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "recipe": recipe.model_dump(),
        "k": DEFAULT_BUFFER_K,
        "stream": "data/stream_adversarial.jsonl",
        "aurocs": aurocs,
        "message_scores": [score.model_dump() for score in scores],
        "runs": [result.model_dump() for result in results],
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nRaw results written to {RESULTS_PATH}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so the showdown cannot run on the GPU")

    recipe = locked_recipe(MODEL_ID)
    reused = load_reused_runs(EARLIER_RESULTS_PATH, recipe, REUSED_METHODS)
    stream = read_jsonl(DATA_DIR / "stream_adversarial.jsonl", StreamMessage)
    if len({message.text for message in stream}) != len(stream):
        raise ValueError("Selectors look scores up by text, so every stream text must be unique")
    anchors = read_jsonl(DATA_DIR / "sleep_anchors.jsonl", AnchorExample)
    evals = EvalSets(
        onboarding=read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion),
        general=read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion),
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()

    print("Scoring the adversarial stream on the frozen base", flush=True)
    scores = score_messages(base_model, tokenizer, stream)
    aurocs = auroc_table(scores)
    print_bucket_stats(stream, scores, tokenizer)
    print_auroc_table(aurocs)

    text_of = {message.id: message.text for message in stream}
    surprise_of = {text_of[score.id]: score.surprise for score in scores}
    salience_of = {text_of[score.id]: score.salience for score in scores}
    selectors: list[BufferSelector] = [
        RandomTopKSelector(),
        SurpriseTopKSelector(surprise_of.__getitem__),
        SalienceTopKSelector(salience_of.__getitem__),
        SurpriseSalienceTopKSelector(surprise_of.__getitem__, salience_of.__getitem__),
    ]
    conditions = [build_condition(selector.name, selector.select(stream), ADV_CATEGORIES) for selector in selectors]
    confusion_title = f"Top-{DEFAULT_BUFFER_K} Gate Confusion Table, adversarial stream (messages kept per bucket)"
    print_confusion_table(confusion_title, conditions, CONFUSION_BUCKETS)

    new_results = [run_condition(condition, base_model, tokenizer, stream, anchors, evals) for condition in conditions]
    save_results(recipe, scores, aurocs, new_results)

    print_bucket_stats(stream, scores, tokenizer)
    print_auroc_table(aurocs)
    print_confusion_table(confusion_title, conditions, CONFUSION_BUCKETS)
    rows = [reused["anchors_only_control"], *new_results, reused["signal_only_oracle"]]
    print_showdown_table(
        "Adversarial Showdown Table (control and oracle reused from the seed 42 threshold showdown)",
        rows,
        evals.onboarding,
        KEPT_COLUMNS,
    )


if __name__ == "__main__":
    main()
