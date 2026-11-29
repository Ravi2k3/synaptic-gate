"""Runs the signal only oracle sweep, then always write over the full stream with the best oracle setting."""

import time
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import contains_all_keywords, score_questions
from synaptic_gate.plasticity import attach_lora, detach_lora, lora_l2_norm, write_message
from synaptic_gate.records import (
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)

MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"
LORA_SEED: int = 0
MIN_GENERAL_FOR_PICK: int = 13
BYTES_PER_MB: int = 1024**2


class WriteSetting(BaseModel):
    model_config = ConfigDict(frozen=True)
    lr: float
    steps: int


ORACLE_SETTINGS: list[WriteSetting] = [
    WriteSetting(lr=5e-4, steps=5),
    WriteSetting(lr=5e-4, steps=15),
    WriteSetting(lr=1e-3, steps=15),
]


class RunResult(BaseModel):
    method: str
    setting: WriteSetting
    writes: int
    onboarding: dict[str, bool]
    general: dict[str, bool]
    lora_norm: float
    wall_time_sec: float
    peak_vram_mb: float


class EvalSets(BaseModel):
    onboarding: list[OnboardingQuestion]
    general: list[GeneralQuestion]


def run(
    method: str,
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    messages: list[StreamMessage],
    setting: WriteSetting,
    evals: EvalSets,
) -> RunResult:
    print(f"\n{method} lr={setting.lr:g} steps={setting.steps}: writing {len(messages)} messages", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = attach_lora(base_model, LORA_SEED)
    try:
        started = time.perf_counter()
        step_losses = [write_message(model, tokenizer, message.text, setting.lr, setting.steps) for message in messages]
        wall_time_sec = time.perf_counter() - started
        first_loss = sum(losses[0] for losses in step_losses) / len(step_losses)
        last_loss = sum(losses[-1] for losses in step_losses) / len(step_losses)
        print(f"  writes done in {wall_time_sec:.0f}s, mean write loss {first_loss:.3f} -> {last_loss:.3f}", flush=True)
        result = RunResult(
            method=method,
            setting=setting,
            writes=len(messages),
            onboarding=score_questions(model, tokenizer, evals.onboarding),
            general=score_questions(model, tokenizer, evals.general),
            lora_norm=lora_l2_norm(model),
            wall_time_sec=wall_time_sec,
            peak_vram_mb=torch.cuda.max_memory_allocated() / BYTES_PER_MB,
        )
    finally:
        detach_lora(model)
    print(f"  onboarding {sum(result.onboarding.values())}/20, general {sum(result.general.values())}/15", flush=True)
    return result


def pick_oracle(results: list[RunResult]) -> RunResult:
    sane = [result for result in results if sum(result.general.values()) >= MIN_GENERAL_FOR_PICK]
    # max keeps the first of equal keys, so ties fall to the earlier, gentler setting.
    return max(sane or results, key=lambda result: (sum(result.onboarding.values()), sum(result.general.values())))


def locate_rules(
    stream: list[StreamMessage],
    onboarding: list[OnboardingQuestion],
) -> list[tuple[str, int]]:
    """Each rule's stream index, found by its direct question's keywords, since the stream carries no rule ids."""
    positions: list[tuple[str, int]] = []
    for question in (question for question in onboarding if question.type == "direct"):
        matches = [
            index
            for index, message in enumerate(stream)
            if message.category == "signal" and contains_all_keywords(message.text, question.expected_keywords)
        ]
        if len(matches) != 1:
            raise ValueError(f"Rule {question.rule_id} matches {len(matches)} signal messages, expected exactly one")
        positions.append((question.rule_id, matches[0]))
    return sorted(positions, key=lambda position: position[1])


def count_passed(
    result: RunResult,
    onboarding: list[OnboardingQuestion],
    question_type: str,
) -> int:
    return sum(result.onboarding[question.id] for question in onboarding if question.type == question_type)


def print_summary(
    results: list[RunResult],
    onboarding: list[OnboardingQuestion],
) -> None:
    header = (
        f"{'method':<14}{'lr':>8}{'steps':>7}{'writes':>8}{'onb_direct':>12}{'onb_applied':>13}{'onb_all':>9}"
        f"{'general_iq':>12}{'lora_l2_norm':>14}{'wall_time_sec':>15}{'peak_vram_mb':>14}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for result in results:
        print(
            f"{result.method:<14}{result.setting.lr:>8g}{result.setting.steps:>7}{result.writes:>8}"
            f"{count_passed(result, onboarding, 'direct'):>9}/10{count_passed(result, onboarding, 'applied'):>10}/10"
            f"{sum(result.onboarding.values()):>6}/20{sum(result.general.values()):>9}/15"
            f"{result.lora_norm:>14.3f}{result.wall_time_sec:>15.1f}{result.peak_vram_mb:>14.0f}"
        )


def print_rule_breakdown(
    oracle: RunResult,
    always: RunResult,
    stream: list[StreamMessage],
    onboarding: list[OnboardingQuestion],
) -> None:
    rule_positions = locate_rules(stream, onboarding)
    question_ids = {(question.rule_id, question.type): question.id for question in onboarding}
    print("\nPer rule, in stream order (D = direct, A = applied, later = writes after this rule's message)")
    header = f"{'rule':<6}{'msg':<9}{'oracle D':>9}{'oracle A':>9}{'later':>7}{'always D':>10}{'always A':>9}{'later':>7}"
    print(header + "\n" + "-" * len(header))
    for signal_index, (rule_id, stream_index) in enumerate(rule_positions):
        marks = [
            "PASS" if result.onboarding[question_ids[(rule_id, question_type)]] else "-"
            for result in (oracle, always)
            for question_type in ("direct", "applied")
        ]
        print(
            f"{rule_id:<6}{stream[stream_index].id:<9}{marks[0]:>9}{marks[1]:>9}"
            f"{len(rule_positions) - signal_index - 1:>7}{marks[2]:>10}{marks[3]:>9}{len(stream) - stream_index - 1:>7}"
        )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so the baseline cannot run on the GPU")

    stream = read_jsonl(DATA_DIR / "stream.jsonl", StreamMessage)
    evals = EvalSets(
        onboarding=read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion),
        general=read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion),
    )
    signal_only = [message for message in stream if message.category == "signal"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    fresh = attach_lora(base_model, LORA_SEED)
    fresh_norm = lora_l2_norm(fresh)
    detach_lora(fresh)

    oracle_results = [
        run("oracle", base_model, tokenizer, signal_only, setting, evals) for setting in ORACLE_SETTINGS
    ]
    best_oracle = pick_oracle(oracle_results)
    always = run("always_write", base_model, tokenizer, stream, best_oracle.setting, evals)

    print(f"\nFresh LoRA norm before any write: {fresh_norm:.3f}")
    print(f"Always write uses the picked oracle setting lr={best_oracle.setting.lr:g} steps={best_oracle.setting.steps}")
    print_summary([*oracle_results, always], evals.onboarding)
    print_rule_breakdown(best_oracle, always, stream, evals.onboarding)


if __name__ == "__main__":
    main()
