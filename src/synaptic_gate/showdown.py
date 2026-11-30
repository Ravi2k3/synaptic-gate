"""The locked sleep recipe, its per condition run and the tables every gating showdown prints."""

import gc
import json
import re
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Optional, TypeVar

import torch
from pydantic import BaseModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import (
    TimedGrade,
    answer_loss,
    grade_questions,
    grade_questions_timed,
    keyword_loss,
    message_loss,
)
from synaptic_gate.gates import salience_score
from synaptic_gate.plasticity import TrainingItem, attach_lora, detach_lora, lora_l2_norm, sleep_consolidate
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
DEFAULT_MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
# org/name with safe characters only, so a model id can never climb out of the results folder.
MODEL_ID_PATTERN: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
ResultT = TypeVar("ResultT")
ADV_CATEGORIES: tuple[Category, ...] =("signal", "adv_common_sense", "adv_noise", "common_sense", "high_entropy_noise")
KESTREL_DISTRACTORS: tuple[Category, ...] = ("adv_common_sense", "adv_noise")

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
    prefill_ms: Optional[float] = None
    ms_per_token: Optional[float] = None


class EvalSets(BaseModel):
    onboarding: list[OnboardingQuestion]
    general: list[GeneralQuestion]


class BucketStats(BaseModel):
    n: int
    tokens: float
    surprise_mean: float
    surprise_std: float
    surprise_min: float
    surprise_max: float
    salience_mean: float
    salience_std: float
    salience_min: float
    salience_max: float


class Timing(BaseModel):
    latency_ms: float
    prefill_ms: float
    ms_per_token: Optional[float]


class ModelProfile(BaseModel):
    model: str
    general_iq: int
    general_responses: dict[str, str]
    buckets: dict[str, BucketStats]
    aurocs: dict[str, dict[str, float]]


def results_dir(
    root: Path,
    model_id: str,
) -> Path:
    """The default model keeps the top level results folder, and every other model gets its own beneath it."""
    if not MODEL_ID_PATTERN.fullmatch(model_id) or ".." in model_id:
        raise ValueError(f"{model_id!r} is not a Hugging Face id of the form org/name with safe characters")
    if model_id == DEFAULT_MODEL_ID:
        return root / "results"
    return root / "results" / model_id.replace("/", "__")


def bucket_stats(
    scores: list[MessageScore],
    token_counts: dict[str, int],
    categories: Sequence[Category],
) -> dict[str, BucketStats]:
    stats: dict[str, BucketStats] = {}
    for category in categories:
        bucket = [score for score in scores if score.category == category]
        surprise = [score.surprise for score in bucket]
        salience = [score.salience for score in bucket]
        stats[category] = BucketStats(
            n=len(bucket),
            tokens=statistics.mean(token_counts[score.id] for score in bucket),
            surprise_mean=statistics.mean(surprise),
            surprise_std=statistics.stdev(surprise),
            surprise_min=min(surprise),
            surprise_max=max(surprise),
            salience_mean=statistics.mean(salience),
            salience_std=statistics.stdev(salience),
            salience_min=min(salience),
            salience_max=max(salience),
        )
    return stats


def signal_aurocs(scores: list[MessageScore]) -> dict[str, dict[str, float]]:
    """AUROC of signal against every other message and against the Kestrel branded distractors, per score."""
    signal = [score for score in scores if score.category == "signal"]
    rest = [score for score in scores if score.category != "signal"]
    branded = [score for score in scores if score.category in KESTREL_DISTRACTORS]
    table: dict[str, dict[str, float]] = {}
    for field in ("surprise", "salience"):
        positives = [getattr(score, field) for score in signal]
        table[field] = {"overall": auroc(positives, [getattr(score, field) for score in rest])}
        if branded:
            table[field]["kestrel_only"] = auroc(positives, [getattr(score, field) for score in branded])
    return table


def build_model_profile(
    model_id: str,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    stream: list[StreamMessage],
    scores: list[MessageScore],
    general: list[GeneralQuestion],
) -> ModelProfile:
    """The base model's general score and how its surprise and salience see each bucket of the stream."""
    graded = grade_questions(model, tokenizer, general)
    token_counts = {message.id: len(tokenizer(message.text).input_ids) for message in stream}
    present = tuple(category for category in ADV_CATEGORIES if any(score.category == category for score in scores))
    return ModelProfile(
        model=model_id,
        general_iq=sum(passed for passed, _ in graded.values()),
        general_responses={question_id: response for question_id, (_, response) in graded.items()},
        buckets=bucket_stats(scores, token_counts, present),
        aurocs=signal_aurocs(scores),
    )


def summarise_timing(grades: Sequence[TimedGrade]) -> Timing:
    decode_speeds = [grade.answer.ms_per_token for grade in grades if grade.answer.ms_per_token is not None]
    return Timing(
        latency_ms=statistics.mean(grade.answer.total_ms for grade in grades),
        prefill_ms=statistics.mean(grade.answer.prefill_ms for grade in grades),
        ms_per_token=statistics.mean(decode_speeds) if decode_speeds else None,
    )


def free_gpu_memory() -> None:
    # Hands cached blocks back to Windows between conditions, since the desktop shares the card.
    gc.collect()
    torch.cuda.empty_cache()


def auroc(
    positives: list[float],
    negatives: list[float],
) -> float:
    """The chance a positive scores above a negative, ties counting half."""
    if not positives or not negatives:
        raise ValueError(f"AUROC needs both sides, got {len(positives)} positives and {len(negatives)} negatives")
    wins = sum((positive > negative) + 0.5 * (positive == negative) for positive in positives for negative in negatives)
    return wins / (len(positives) * len(negatives))


def top_k_recall(
    positives: list[float],
    negatives: list[float],
    k: int,
) -> float:
    """Share of the positives among the k highest scores, ties ranked against the positives."""
    if not 1 <= k <= len(positives) + len(negatives):
        raise ValueError(f"k must be between 1 and {len(positives) + len(negatives)}, got {k}")
    ranked = sorted([(score, False) for score in positives] + [(score, True) for score in negatives], key=lambda pair: (-pair[0], not pair[1]))
    return sum(not is_negative for _, is_negative in ranked[:k]) / len(positives)


def measure_peak_mb(compute: Callable[[], ResultT]) -> tuple[ResultT, float]:
    """Runs one phase from a clean peak counter, so its peak counts that phase alone."""
    free_gpu_memory()
    torch.cuda.reset_peak_memory_stats()
    result = compute()
    torch.cuda.synchronize()
    return result, torch.cuda.max_memory_allocated() / BYTES_PER_MB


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
    buffer_items: Optional[Sequence[TrainingItem]] = None,
) -> RunResult:
    """Sleeps on the condition's messages, or on buffer_items made from them such as dreams, then evaluates."""
    by_id = {message.id: message for message in stream}
    buffer = list(buffer_items) if buffer_items is not None else [by_id[message_id].text for message_id in condition.buffer_ids]
    # An empty buffer gets the anchors only recipe, so no condition trains 300 anchor steps.
    buffer_steps = BUFFER_STEPS if buffer else 0
    print(
        f"\n{condition.method} seed {seed}: {buffer_steps} buffer steps over {len(buffer)} items "
        f"from {len(condition.buffer_ids)} messages, "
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
        graded = grade_questions_timed(model, tokenizer, evals.onboarding)
        general = grade_questions_timed(model, tokenizer, evals.general)
        timing = summarise_timing([*graded.values(), *general.values()])
        onboarding = [
            QuestionResult(
                id=question.id,
                passed=graded[question.id].passed,
                response=graded[question.id].answer.response,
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
            general={question_id: grade.passed for question_id, grade in general.items()},
            general_responses={question_id: grade.answer.response for question_id, grade in general.items()},
            lora_norm=lora_l2_norm(model),
            wall_time_sec=wall_time_sec,
            peak_vram_mb=torch.cuda.max_memory_allocated() / BYTES_PER_MB,
            seed=seed,
            latency_ms=timing.latency_ms,
            prefill_ms=timing.prefill_ms,
            ms_per_token=timing.ms_per_token,
        )
    finally:
        detach_lora(model)
        free_gpu_memory()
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
