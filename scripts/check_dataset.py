"""Shows sample rows, the frozen base model's surprise per bucket, and its zero update eval scores."""

import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from synaptic_gate.evaluation import answer_question, contains_all_keywords, message_loss
from synaptic_gate.records import (
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)

MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"
SAMPLES_PER_BUCKET: int = 3
PREVIEW_CHARS: int = 110
BYTES_PER_MB: int = 1024**2


def print_samples(stream: list[StreamMessage]) -> None:
    for category in ("signal", "common_sense", "high_entropy_noise"):
        print(f"\n[{category}]")
        for message in [message for message in stream if message.category == category][:SAMPLES_PER_BUCKET]:
            print(f"  {message.id}  {message.text}")


def print_loss_stats(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    stream: list[StreamMessage],
) -> None:
    losses: dict[str, list[float]] = {}
    token_counts: dict[str, list[int]] = {}
    for message in stream:
        losses.setdefault(message.category, []).append(message_loss(model, tokenizer, message.text))
        token_counts.setdefault(message.category, []).append(len(tokenizer(message.text).input_ids))
    print(
        f"\n{'bucket':<20}{'n':>4}{'mean':>8}{'std':>8}{'min':>8}{'max':>8}"
        f"{'mean_tokens':>13}{'std_tokens':>12}"
    )
    for category, values in losses.items():
        counts = token_counts[category]
        print(
            f"{category:<20}{len(values):>4}{statistics.mean(values):>8.3f}{statistics.stdev(values):>8.3f}"
            f"{min(values):>8.3f}{max(values):>8.3f}{statistics.mean(counts):>13.1f}{statistics.stdev(counts):>12.1f}"
        )


def score_questions(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    questions: list[GeneralQuestion],
) -> list[bool]:
    results: list[bool] = []
    for question in questions:
        response = answer_question(model, tokenizer, question.question)
        passed = contains_all_keywords(response, question.expected_keywords)
        results.append(passed)
        preview = " ".join(response.split())[:PREVIEW_CHARS]
        print(f"  {'PASS' if passed else 'fail'}  {question.id}  {question.expected_keywords}  -> {preview}")
    return results


def print_accuracy(
    label: str,
    results: list[bool],
) -> None:
    print(f"  {label:<28}{sum(results):>3}/{len(results):<3}{100 * sum(results) / len(results):>6.1f}%")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so the baseline cannot run on the GPU")

    stream = read_jsonl(DATA_DIR / "stream.jsonl", StreamMessage)
    onboarding = read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion)
    general = read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion)
    print_samples(stream)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()

    print("\nSurprise: mean token cross entropy per message, frozen base model")
    print_loss_stats(model, tokenizer, stream)

    print("\nOnboarding eval, 0 updates, empty history")
    onboarding_results = score_questions(model, tokenizer, onboarding)
    print("\nGeneral eval, 0 updates, empty history")
    general_results = score_questions(model, tokenizer, general)

    print("\nBaseline scores")
    for question_type in ("direct", "applied"):
        print_accuracy(
            f"onboarding {question_type}",
            [passed for question, passed in zip(onboarding, onboarding_results) if question.type == question_type],
        )
    print_accuracy("onboarding all", onboarding_results)
    print_accuracy("general", general_results)
    print(f"\nPeak VRAM: {torch.cuda.max_memory_allocated() / BYTES_PER_MB:.0f} MB")


if __name__ == "__main__":
    main()
