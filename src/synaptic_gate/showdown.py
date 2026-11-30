"""The locked sleep recipe, its per condition run and the tables every gating showdown prints."""

import json
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Optional

import torch
from pydantic import BaseModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_loss, grade_questions, keyword_loss, message_loss
from synaptic_gate.gates import salience_score
from synaptic_gate.plasticity import attach_lora, detach_lora, lora_l2_norm, sleep_consolidate
from synaptic_gate.records import (
    AnchorExample,
    Category,
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
)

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
MS_PER_SEC: float = 1000.0

# A table column: its label, the categories it sums and the count it is out of.
Bucket = tuple[str, tuple[Category, ...], int]
DEFAULT_BUCKETS: tuple[Bucket, ...] = (
    ("signal", ("signal",), 10),
    ("common_sense", ("common_sense",), 45),
    ("noise", ("high_entropy_noise",), 45),
)
DEFAULT_KEPT_COLUMNS: tuple[Bucket, ...] = (
    ("sig_kept", ("signal",), 10),
    ("noise_kept", ("high_entropy_noise",), 45),
)


class Recipe(BaseModel):
    model: str
    seed: int
    lr: float
    buffer_steps: int
    anchor_steps: int
    goal_card: str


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
    # Runs saved before seeds varied ran at seed 42 and recorded no latency.
    seed: int = SEED
    latency_ms: Optional[float] = None


class EvalSets(BaseModel):
    onboarding: list[OnboardingQuestion]
    general: list[GeneralQuestion]


def auroc(
    positives: list[float],
    negatives: list[float],
) -> float:
    """The chance a positive scores above a negative, ties counting half."""
    if not positives or not negatives:
        raise ValueError(f"AUROC needs both sides, got {len(positives)} positives and {len(negatives)} negatives")
    wins = sum((positive > negative) + 0.5 * (positive == negative) for positive in positives for negative in negatives)
    return wins / (len(positives) * len(negatives))


def load_reused_runs(
    path: Path,
    recipe: Recipe,
    methods: Sequence[str],
) -> dict[str, RunResult]:
    """Earlier runs to show beside new ones, refused if their recipe differs from this one."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    earlier_recipe = Recipe.model_validate(payload["recipe"])
    if earlier_recipe != recipe:
        raise ValueError(f"{path} ran {earlier_recipe}, not the locked {recipe}, so its rows cannot be reused")
    runs = {run.condition.method: run for run in (RunResult.model_validate(item) for item in payload["runs"])}
    missing = [method for method in methods if method not in runs]
    if missing:
        raise ValueError(f"{path} holds no run for {missing}")
    return {method: runs[method] for method in methods}


def cached_run(
    path: Path,
    method: str,
    seed: int,
    compute: Callable[[], RunResult],
) -> RunResult:
    """Reuses a run saved at path, or computes it and saves it, so a crash never loses a finished run."""
    if path.exists():
        run = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
        if run.condition.method != method or run.seed != seed:
            raise ValueError(f"{path} holds {run.condition.method} at seed {run.seed}, expected {method} at seed {seed}")
        print(f"\n{method} seed {seed}: reusing the saved run in {path.name}", flush=True)
        return run
    run = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the target and moved over it, so a crash mid write never leaves a half file to reuse.
    partial = path.with_name(path.name + ".partial")
    partial.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    partial.replace(path)
    return run


def locked_recipe(
    model_id: str,
    seed: int = SEED,
) -> Recipe:
    return Recipe(
        model=model_id,
        seed=seed,
        lr=SLEEP_LR,
        buffer_steps=BUFFER_STEPS,
        anchor_steps=ANCHOR_STEPS,
        goal_card=GOAL_CARD,
    )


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
    categories: Sequence[Category] = CATEGORIES,
) -> Condition:
    # The category is read here for the analysis table only, after the gate has decided.
    kept = {category: sum(message.category == category for message in buffer) for category in categories}
    return Condition(method=method, buffer_ids=[message.id for message in buffer], kept=kept)


def run_condition(
    condition: Condition,
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    stream: list[StreamMessage],
    anchors: list[AnchorExample],
    evals: EvalSets,
    seed: int = SEED,
) -> RunResult:
    by_id = {message.id: message for message in stream}
    buffer = [by_id[message_id].text for message_id in condition.buffer_ids]
    # An empty buffer gets the anchors only recipe, so no condition trains 300 anchor steps.
    buffer_steps = BUFFER_STEPS if buffer else 0
    print(
        f"\n{condition.method} seed {seed}: {buffer_steps} buffer steps over {len(buffer)} messages, "
        f"{ANCHOR_STEPS} anchor steps",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    model = attach_lora(base_model, seed)
    try:
        started = time.perf_counter()
        sleep_consolidate(model, tokenizer, buffer, SLEEP_LR, buffer_steps + ANCHOR_STEPS, seed, anchors)
        wall_time_sec = time.perf_counter() - started
        print(f"  sleep done in {wall_time_sec:.0f}s", flush=True)
        eval_started = time.perf_counter()
        graded = grade_questions(model, tokenizer, evals.onboarding)
        general = grade_questions(model, tokenizer, evals.general)
        latency_ms = MS_PER_SEC * (time.perf_counter() - eval_started) / (len(evals.onboarding) + len(evals.general))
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
            seed=seed,
            latency_ms=latency_ms,
        )
    finally:
        detach_lora(model)
        # Hands cached blocks back to Windows between runs, since the desktop shares this 6 GB card.
        torch.cuda.empty_cache()
    print(
        f"  onboarding {sum(item.passed for item in onboarding)}/20, general {sum(result.general.values())}/15, "
        f"answer loss {statistics.mean(item.answer_loss for item in onboarding):.3f}, "
        f"keyword loss {statistics.mean(item.keyword_loss for item in onboarding):.3f}",
        flush=True,
    )
    return result


def print_confusion_table(
    title: str,
    conditions: list[Condition],
    buckets: Sequence[Bucket] = DEFAULT_BUCKETS,
) -> None:
    widths = [max(len(label), 5) + 2 for label, _, _ in buckets]
    header = (
        f"{'gate':<24}"
        + "".join(f"{label:>{width}}" for (label, _, _), width in zip(buckets, widths))
        + f"{'buffer_size':>13}{'precision':>11}{'recall':>8}"
    )
    print(f"\n{title}\n" + header + "\n" + "-" * len(header))
    for condition in conditions:
        size = len(condition.buffer_ids)
        signal = condition.kept.get("signal", 0)
        precision = f"{signal / size:.2f}" if size else "-"
        cells = "".join(
            f"{f'{kept_count(condition, categories)}/{total}':>{width}}"
            for (_, categories, total), width in zip(buckets, widths)
        )
        print(f"{condition.method:<24}{cells}{size:>13}{precision:>11}{signal / SIGNAL_TOTAL:>8.2f}")


def kept_count(
    condition: Condition,
    categories: Sequence[Category],
) -> int:
    return sum(condition.kept.get(category, 0) for category in categories)


def print_showdown_table(
    title: str,
    results: list[RunResult],
    onboarding: list[OnboardingQuestion],
    kept_columns: Sequence[Bucket] = DEFAULT_KEPT_COLUMNS,
) -> None:
    types = {question.id: question.type for question in onboarding}
    widths = [len(label) + 2 for label, _, _ in kept_columns]
    header = (
        f"{'method':<24}{'buffer_size':>13}"
        + "".join(f"{label:>{width}}" for (label, _, _), width in zip(kept_columns, widths))
        + f"{'onb_answer_loss':>17}{'onb_keyword_loss':>18}{'onb_direct':>12}{'onb_applied':>13}{'onb_all':>9}"
        f"{'general_iq':>12}{'lora_l2_norm':>14}{'wall_time_sec':>15}"
    )
    print(f"\n{title}\n" + header + "\n" + "-" * len(header))
    for result in results:
        items = result.onboarding
        direct = sum(item.passed for item in items if types[item.id] == "direct")
        applied = sum(item.passed for item in items if types[item.id] == "applied")
        kept_cells = "".join(
            f"{f'{kept_count(result.condition, categories)}/{total}':>{width}}"
            for (_, categories, total), width in zip(kept_columns, widths)
        )
        print(
            f"{result.condition.method:<24}{len(result.condition.buffer_ids):>13}{kept_cells}"
            f"{statistics.mean(item.answer_loss for item in items):>17.3f}"
            f"{statistics.mean(item.keyword_loss for item in items):>18.3f}{direct:>9}/10{applied:>10}/10"
            f"{direct + applied:>6}/20{sum(result.general.values()):>9}/15{result.lora_norm:>14.3f}"
            f"{result.wall_time_sec:>15.1f}"
        )
