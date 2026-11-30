"""Scores the stream with each write gate, then sleeps on each gate's buffer with the locked recipe and compares."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from synaptic_gate.gates import (
    AlwaysWriteGate,
    SalienceOnlyGate,
    SurpriseAndSalienceGate,
    SurpriseOnlyGate,
    WriteGate,
    select_buffer,
)
from synaptic_gate.records import (
    AnchorExample,
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)
from synaptic_gate.showdown import (
    GOAL_CARD,
    EvalSets,
    MessageScore,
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
RESULTS_PATH: Path = ROOT_DIR / "results" / "gating_showdown.json"
CONFUSION_TITLE: str = "Gate Confusion Table (messages kept per category)"


def save_results(
    scores: list[MessageScore],
    results: list[RunResult],
) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "recipe": locked_recipe(MODEL_ID).model_dump(),
        "message_scores": [score.model_dump() for score in scores],
        "runs": [result.model_dump() for result in results],
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nRaw results written to {RESULTS_PATH}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so the showdown cannot run on the GPU")

    stream = read_jsonl(DATA_DIR / "stream.jsonl", StreamMessage)
    anchors = read_jsonl(DATA_DIR / "sleep_anchors.jsonl", AnchorExample)
    evals = EvalSets(
        onboarding=read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion),
        general=read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion),
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()

    # Every gate decides on the frozen base, before any LoRA exists, since writes happen only at sleep.
    print("Scoring the stream on the frozen base", flush=True)
    scores = score_messages(base_model, tokenizer, stream)
    gates: list[WriteGate] = [
        AlwaysWriteGate(),
        SurpriseOnlyGate(base_model, tokenizer),
        SalienceOnlyGate(base_model, tokenizer, GOAL_CARD),
        SurpriseAndSalienceGate(base_model, tokenizer, GOAL_CARD),
    ]
    gated = [build_condition(gate.name, select_buffer(gate, stream)) for gate in gates]
    oracle = build_condition("signal_only_oracle", [message for message in stream if message.category == "signal"])
    print_confusion_table(CONFUSION_TITLE, [*gated, oracle])

    conditions = [build_condition("anchors_only_control", []), *gated, oracle]
    results = [run_condition(condition, base_model, tokenizer, stream, anchors, evals) for condition in conditions]
    save_results(scores, results)
    print_confusion_table(CONFUSION_TITLE, [*gated, oracle])
    print_showdown_table("Showdown Table", results, evals.onboarding)


if __name__ == "__main__":
    main()
