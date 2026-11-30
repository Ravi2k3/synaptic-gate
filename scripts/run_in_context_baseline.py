"""Scores a frozen base with the adversarial stream's notes put in the prompt, the MEMORY.md style alternative to sleep."""

import argparse
import json
import statistics
from pathlib import Path
from typing import Optional

import torch
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_loss, format_memory, grade_questions_timed, keyword_loss, warm_up
from synaptic_gate.gates import SurpriseSalienceTopKSelector
from synaptic_gate.records import GeneralQuestion, OnboardingQuestion, StreamMessage, read_jsonl
from synaptic_gate.showdown import (
    DEFAULT_MODEL_ID,
    EvalSets,
    QuestionResult,
    build_model_profile,
    free_gpu_memory,
    measure_peak_mb,
    results_dir,
    score_messages,
    summarise_timing,
)

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
RESULTS_NAME: str = "in_context_baseline.json"


class InContextResult(BaseModel):
    method: str
    notes: int
    onboarding: list[QuestionResult]
    general: dict[str, bool]
    general_responses: dict[str, str]
    mean_prompt_tokens: float
    extra_prompt_tokens: float
    latency_ms: float
    prefill_ms: float
    ms_per_token: Optional[float]
    peak_gen_vram_mb: float
    peak_loss_vram_mb: float
    # The larger of the two phases, kept so readers of older files still find it.
    peak_vram_mb: float


def run_in_context(
    method: str,
    notes: list[str],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    evals: EvalSets,
    baseline_prompt_tokens: Optional[float],
) -> InContextResult:
    memory = format_memory(notes) if notes else None
    print(f"\n{method}: {len(notes)} notes in the prompt", flush=True)
    # Generation and loss scoring run as separate phases, since scoring materialises logits over the whole
    # vocabulary for every prompt token, which would otherwise pass for the memory cost of answering.
    (onboarding_graded, general_graded), peak_gen_vram_mb = measure_peak_mb(
        lambda: (
            grade_questions_timed(model, tokenizer, evals.onboarding, memory),
            grade_questions_timed(model, tokenizer, evals.general, memory),
        )
    )
    losses, peak_loss_vram_mb = measure_peak_mb(
        lambda: {
            question.id: (
                answer_loss(model, tokenizer, question.question, question.gold_answer, memory),
                keyword_loss(model, tokenizer, question.question, question.gold_answer, question.expected_keywords, memory),
            )
            for question in evals.onboarding
        }
    )
    every_grade = [*onboarding_graded.values(), *general_graded.values()]
    timing = summarise_timing(every_grade)
    onboarding = [
        QuestionResult(
            id=question.id,
            passed=onboarding_graded[question.id].passed,
            response=onboarding_graded[question.id].answer.response,
            answer_loss=losses[question.id][0],
            keyword_loss=losses[question.id][1],
        )
        for question in evals.onboarding
    ]
    mean_prompt_tokens = statistics.mean(grade.answer.prompt_tokens for grade in every_grade)
    result = InContextResult(
        method=method,
        notes=len(notes),
        onboarding=onboarding,
        general={question_id: grade.passed for question_id, grade in general_graded.items()},
        general_responses={question_id: grade.answer.response for question_id, grade in general_graded.items()},
        mean_prompt_tokens=mean_prompt_tokens,
        extra_prompt_tokens=mean_prompt_tokens - (baseline_prompt_tokens or mean_prompt_tokens),
        latency_ms=timing.latency_ms,
        prefill_ms=timing.prefill_ms,
        ms_per_token=timing.ms_per_token,
        peak_gen_vram_mb=peak_gen_vram_mb,
        peak_loss_vram_mb=peak_loss_vram_mb,
        peak_vram_mb=max(peak_gen_vram_mb, peak_loss_vram_mb),
    )
    free_gpu_memory()
    print(
        f"  onboarding {sum(item.passed for item in onboarding)}/20, general {sum(result.general.values())}/15, "
        f"keyword loss {statistics.mean(item.keyword_loss for item in onboarding):.3f}, "
        f"{result.mean_prompt_tokens:.0f} prompt tokens, prefill {result.prefill_ms:.0f} ms, "
        f"generation VRAM {peak_gen_vram_mb:.0f} MB, scoring VRAM {peak_loss_vram_mb:.0f} MB",
        flush=True,
    )
    return result


def print_table(
    results: list[InContextResult],
    onboarding: list[OnboardingQuestion],
) -> None:
    types = {question.id: question.type for question in onboarding}
    header = (
        f"{'method':<30}{'notes':>7}{'onb_answer_loss':>17}{'onb_keyword_loss':>18}{'onb_direct':>12}{'onb_applied':>13}"
        f"{'onb_all':>9}{'general_iq':>12}{'prompt_tokens':>15}{'extra_tokens':>14}{'prefill_ms':>12}"
        f"{'ms_per_token':>14}{'latency_ms':>12}{'gen_vram_mb':>13}{'loss_vram_mb':>14}"
    )
    print("\nIn-Context MEMORY.md Baselines, frozen base, 0 weight updates\n" + header + "\n" + "-" * len(header))
    for result in results:
        items = result.onboarding
        direct = sum(item.passed for item in items if types[item.id] == "direct")
        applied = sum(item.passed for item in items if types[item.id] == "applied")
        decode = f"{result.ms_per_token:.1f}" if result.ms_per_token is not None else "-"
        print(
            f"{result.method:<30}{result.notes:>7}{statistics.mean(item.answer_loss for item in items):>17.3f}"
            f"{statistics.mean(item.keyword_loss for item in items):>18.3f}{direct:>9}/10{applied:>10}/10"
            f"{direct + applied:>6}/20{sum(result.general.values()):>9}/15{result.mean_prompt_tokens:>15.1f}"
            f"{result.extra_prompt_tokens:>14.1f}{result.prefill_ms:>12.0f}{decode:>14}{result.latency_ms:>12.0f}"
            f"{result.peak_gen_vram_mb:>13.0f}{result.peak_loss_vram_mb:>14.0f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face chat model id, org/name")
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so the baseline cannot run on the GPU")
    model_id: str = parse_args().model
    results_path = results_dir(ROOT_DIR, model_id) / RESULTS_NAME

    stream = read_jsonl(DATA_DIR / "stream_adversarial.jsonl", StreamMessage)
    evals = EvalSets(
        onboarding=read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion),
        general=read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
    warm_up(model, tokenizer)

    print(f"Scoring the adversarial stream on the frozen base of {model_id}", flush=True)
    scores = score_messages(model, tokenizer, stream)
    profile = build_model_profile(model_id, model, tokenizer, stream, scores, evals.general)
    by_id = {score.id: score for score in scores}
    surprise_of = {message.text: by_id[message.id].surprise for message in stream}
    salience_of = {message.text: by_id[message.id].salience for message in stream}
    selected = SurpriseSalienceTopKSelector(surprise_of.__getitem__, salience_of.__getitem__).select(stream)

    no_memory = run_in_context("no_memory", [], model, tokenizer, evals, None)
    results = [
        no_memory,
        run_in_context(
            "in_context_all_100", [message.text for message in stream], model, tokenizer, evals, no_memory.mean_prompt_tokens
        ),
        run_in_context(
            "in_context_top15_two_stage",
            [message.text for message in selected],
            model,
            tokenizer,
            evals,
            no_memory.mean_prompt_tokens,
        ),
    ]
    results_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model_id,
        "stream": "data/stream_adversarial.jsonl",
        "profile": profile.model_dump(),
        "top15_ids": [message.id for message in selected],
        "runs": [result.model_dump() for result in results],
    }
    results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nRaw results written to {results_path}")
    print_table(results, evals.onboarding)


if __name__ == "__main__":
    main()
