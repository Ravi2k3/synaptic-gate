"""Fills a fixed 15 message buffer with each label free selector, sleeps on it with the locked recipe and compares."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)
from synaptic_gate.showdown import (
    EvalSets,
    MessageScore,
    Recipe,
    RunResult,
    build_condition,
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
RESULTS_PATH: Path = ROOT_DIR / "results" / "topk_showdown.json"
REUSED_METHODS: tuple[str, ...] = ("anchors_only_control", "signal_only_oracle")


def load_reused_runs(recipe: Recipe) -> dict[str, RunResult]:
    """The seed 42 control and oracle from the threshold showdown, refused if their recipe differs from this one."""
    payload = json.loads(EARLIER_RESULTS_PATH.read_text(encoding="utf-8"))
    earlier_recipe = Recipe.model_validate(payload["recipe"])
    if earlier_recipe != recipe:
        raise ValueError(f"{EARLIER_RESULTS_PATH} ran {earlier_recipe}, not the locked {recipe}, so its rows cannot be reused")
    runs = {run.condition.method: run for run in (RunResult.model_validate(item) for item in payload["runs"])}
    missing = [method for method in REUSED_METHODS if method not in runs]
    if missing:
        raise ValueError(f"{EARLIER_RESULTS_PATH} holds no run for {missing}")
    return {method: runs[method] for method in REUSED_METHODS}


def save_results(
    recipe: Recipe,
    scores: list[MessageScore],
    results: list[RunResult],
) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "recipe": recipe.model_dump(),
        "k": DEFAULT_BUFFER_K,
        "message_scores": [score.model_dump() for score in scores],
        "runs": [result.model_dump() for result in results],
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nRaw results written to {RESULTS_PATH}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so the showdown cannot run on the GPU")

    recipe = locked_recipe(MODEL_ID)
    reused = load_reused_runs(recipe)
    stream = read_jsonl(DATA_DIR / "stream.jsonl", StreamMessage)
    if len({message.text for message in stream}) != len(stream):
        raise ValueError("Selectors look scores up by text, so every stream text must be unique")
    anchors = read_jsonl(DATA_DIR / "sleep_anchors.jsonl", AnchorExample)
    evals = EvalSets(
        onboarding=read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion),
        general=read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion),
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()

    # One score per message on the frozen base, so the selectors and the saved scores agree.
    print("Scoring the stream on the frozen base", flush=True)
    scores = score_messages(base_model, tokenizer, stream)
    text_of = {message.id: message.text for message in stream}
    surprise_of = {text_of[score.id]: score.surprise for score in scores}
    salience_of = {text_of[score.id]: score.salience for score in scores}
    selectors: list[BufferSelector] = [
        RandomTopKSelector(),
        SurpriseTopKSelector(surprise_of.__getitem__),
        SalienceTopKSelector(salience_of.__getitem__),
        SurpriseSalienceTopKSelector(surprise_of.__getitem__, salience_of.__getitem__),
    ]
    conditions = [build_condition(selector.name, selector.select(stream)) for selector in selectors]
    confusion_title = f"Top-{DEFAULT_BUFFER_K} Gate Confusion Table (messages kept per category)"
    print_confusion_table(confusion_title, conditions)

    new_results = [run_condition(condition, base_model, tokenizer, stream, anchors, evals) for condition in conditions]
    save_results(recipe, scores, new_results)
    print_confusion_table(confusion_title, conditions)
    rows = [reused["anchors_only_control"], *new_results, reused["signal_only_oracle"]]
    print_showdown_table("Top-K Showdown Table (control and oracle reused from the seed 42 threshold showdown)", rows, evals.onboarding)


if __name__ == "__main__":
    main()
