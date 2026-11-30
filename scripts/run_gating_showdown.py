"""Scores the stream with each write gate, then sleeps on each gate's buffer with the locked recipe and compares."""

import json
import statistics
import time
from pathlib import Path

import torch
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_loss, grade_questions, keyword_loss, message_loss
from synaptic_gate.gates import (
    AlwaysWriteGate,
    SalienceOnlyGate,
    SurpriseAndSalienceGate,
    SurpriseOnlyGate,
    WriteGate,
    salience_score,
    select_buffer,
)
from synaptic_gate.plasticity import attach_lora, detach_lora, lora_l2_norm, sleep_consolidate
from synaptic_gate.records import (
    AnchorExample,
    Category,
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)

MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
RESULTS_PATH: Path = ROOT_DIR / "results" / "gating_showdown.json"
SEED: int = 42
SLEEP_LR: float = 2.5e-4
BUFFER_STEPS: int = 150
ANCHOR_STEPS: int = 150
GOAL_CARD: str = (
    "Role: New backend engineer onboarding at Kestrel Labs. Goal: Remember company-specific engineering rules, "
    "workflows, systems, and team policies."
)
CATEGORIES: tuple[Category, ...] = ("signal", "common_sense", "high_entropy_noise")
SIGNAL_TOTAL: int = 10
BYTES_PER_MB: int = 1024**2


class MessageScore(BaseModel):
    id: str
    category: Category
    surprise: float
    salience: float


class Condition(BaseModel):
    method: str
    buffer_ids: list[str]
    kept: dict[str, int]


class QuestionResult(BaseModel):
    id: str
    passed: bool
    response: str
    answer_loss: float
    keyword_loss: float


class RunResult(BaseModel):
    condition: Condition
    buffer_steps: int
    anchor_steps: int
    onboarding: list[QuestionResult]
    general: dict[str, bool]
    general_responses: dict[str, str]
    lora_norm: float
    wall_time_sec: float
    peak_vram_mb: float


class EvalSets(BaseModel):
    onboarding: list[OnboardingQuestion]
    general: list[GeneralQuestion]


def score_messages(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    stream: list[StreamMessage],
) -> list[MessageScore]:
    return [
        MessageScore(
            id=message.id,
            category=message.category,
            surprise=message_loss(base_model, tokenizer, message.text),
            salience=salience_score(base_model, tokenizer, GOAL_CARD, message.text),
        )
        for message in stream
    ]


def build_condition(
    method: str,
    buffer: list[StreamMessage],
) -> Condition:
    # The category is read here for the analysis table only, after the gate has decided.
    kept = {category: sum(message.category == category for message in buffer) for category in CATEGORIES}
    return Condition(method=method, buffer_ids=[message.id for message in buffer], kept=kept)


def run_condition(
    condition: Condition,
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    stream: list[StreamMessage],
    anchors: list[AnchorExample],
    evals: EvalSets,
) -> RunResult:
    by_id = {message.id: message for message in stream}
    buffer = [by_id[message_id].text for message_id in condition.buffer_ids]
    # An empty buffer gets the anchors only recipe, so no condition trains 300 anchor steps.
    buffer_steps = BUFFER_STEPS if buffer else 0
    print(f"\n{condition.method}: {buffer_steps} buffer steps over {len(buffer)} messages, {ANCHOR_STEPS} anchor steps", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = attach_lora(base_model, SEED)
    try:
        started = time.perf_counter()
        sleep_consolidate(model, tokenizer, buffer, SLEEP_LR, buffer_steps + ANCHOR_STEPS, SEED, anchors)
        wall_time_sec = time.perf_counter() - started
        print(f"  sleep done in {wall_time_sec:.0f}s", flush=True)
        graded = grade_questions(model, tokenizer, evals.onboarding)
        onboarding = [
            QuestionResult(
                id=question.id,
                passed=graded[question.id][0],
                response=graded[question.id][1],
                answer_loss=answer_loss(model, tokenizer, question.question, question.gold_answer),
                keyword_loss=keyword_loss(
                    model, tokenizer, question.question, question.gold_answer, question.expected_keywords
                ),
            )
            for question in evals.onboarding
        ]
        general = grade_questions(model, tokenizer, evals.general)
        result = RunResult(
            condition=condition,
            buffer_steps=buffer_steps,
            anchor_steps=ANCHOR_STEPS,
            onboarding=onboarding,
            general={question_id: passed for question_id, (passed, _) in general.items()},
            general_responses={question_id: response for question_id, (_, response) in general.items()},
            lora_norm=lora_l2_norm(model),
            wall_time_sec=wall_time_sec,
            peak_vram_mb=torch.cuda.max_memory_allocated() / BYTES_PER_MB,
        )
    finally:
        detach_lora(model)
    print(
        f"  onboarding {sum(item.passed for item in onboarding)}/20, general {sum(result.general.values())}/15, "
        f"answer loss {statistics.mean(item.answer_loss for item in onboarding):.3f}, "
        f"keyword loss {statistics.mean(item.keyword_loss for item in onboarding):.3f}",
        flush=True,
    )
    return result


def print_confusion_table(conditions: list[Condition]) -> None:
    header = f"{'gate':<22}{'signal':>9}{'common_sense':>14}{'noise':>8}{'buffer_size':>13}{'precision':>11}{'recall':>8}"
    print("\nGate Confusion Table (messages kept per category)\n" + header + "\n" + "-" * len(header))
    for condition in conditions:
        size = len(condition.buffer_ids)
        signal = condition.kept["signal"]
        precision = f"{signal / size:.2f}" if size else "-"
        print(
            f"{condition.method:<22}{signal:>6}/10{condition.kept['common_sense']:>11}/45"
            f"{condition.kept['high_entropy_noise']:>5}/45{size:>13}{precision:>11}{signal / SIGNAL_TOTAL:>8.2f}"
        )


def print_showdown_table(
    results: list[RunResult],
    onboarding: list[OnboardingQuestion],
) -> None:
    types = {question.id: question.type for question in onboarding}
    header = (
        f"{'method':<22}{'buffer_size':>13}{'sig_kept':>10}{'noise_kept':>12}{'onb_answer_loss':>17}"
        f"{'onb_keyword_loss':>18}{'onb_direct':>12}{'onb_applied':>13}{'onb_all':>9}{'general_iq':>12}"
        f"{'lora_l2_norm':>14}{'wall_time_sec':>15}"
    )
    print("\nShowdown Table\n" + header + "\n" + "-" * len(header))
    for result in results:
        items = result.onboarding
        direct = sum(item.passed for item in items if types[item.id] == "direct")
        applied = sum(item.passed for item in items if types[item.id] == "applied")
        print(
            f"{result.condition.method:<22}{len(result.condition.buffer_ids):>13}"
            f"{result.condition.kept['signal']:>7}/10{result.condition.kept['high_entropy_noise']:>9}/45"
            f"{statistics.mean(item.answer_loss for item in items):>17.3f}"
            f"{statistics.mean(item.keyword_loss for item in items):>18.3f}{direct:>9}/10{applied:>10}/10"
            f"{direct + applied:>6}/20{sum(result.general.values()):>9}/15{result.lora_norm:>14.3f}"
            f"{result.wall_time_sec:>15.1f}"
        )


def save_results(
    scores: list[MessageScore],
    results: list[RunResult],
) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "recipe": {
            "model": MODEL_ID,
            "seed": SEED,
            "lr": SLEEP_LR,
            "buffer_steps": BUFFER_STEPS,
            "anchor_steps": ANCHOR_STEPS,
            "goal_card": GOAL_CARD,
        },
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
    print_confusion_table([*gated, oracle])

    conditions = [build_condition("anchors_only_control", []), *gated, oracle]
    results = [run_condition(condition, base_model, tokenizer, stream, anchors, evals) for condition in conditions]
    save_results(scores, results)
    print_confusion_table([*gated, oracle])
    print_showdown_table(results, evals.onboarding)


if __name__ == "__main__":
    main()
