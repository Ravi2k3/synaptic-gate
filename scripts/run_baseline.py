"""Runs the signal only oracle sweep, then always write over the full stream with the best sane oracle setting."""

import time
from pathlib import Path
from typing import Literal, Optional

import torch
from pydantic import BaseModel, ConfigDict
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import contains_all_keywords, message_loss, score_questions
from synaptic_gate.plasticity import attach_lora, detach_lora, lora_l2_norm, make_optimizer, write_message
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
    # fresh builds a new AdamW per write, persistent keeps one AdamW for the whole stream.
    optimizer: Literal["fresh", "persistent"]

    @property
    def label(self) -> str:
        return f"{self.optimizer[0]}{self.lr:g}x{self.steps}"


ORACLE_SETTINGS: list[WriteSetting] = [
    WriteSetting(lr=1e-4, steps=2, optimizer="fresh"),
    WriteSetting(lr=1e-4, steps=3, optimizer="fresh"),
    WriteSetting(lr=2e-4, steps=2, optimizer="fresh"),
    WriteSetting(lr=5e-5, steps=3, optimizer="persistent"),
    WriteSetting(lr=1e-4, steps=3, optimizer="persistent"),
    WriteSetting(lr=2e-4, steps=3, optimizer="persistent"),
]


class RunResult(BaseModel):
    method: str
    setting: WriteSetting
    writes: int
    onboarding: dict[str, bool]
    general: dict[str, bool]
    mean_post_write_loss: float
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
    print(f"\n{method} {setting.label}: writing {len(messages)} messages", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = attach_lora(base_model, LORA_SEED)
    try:
        optimizer = make_optimizer(model, setting.lr) if setting.optimizer == "persistent" else None
        pre_write_losses: list[float] = []
        post_write_losses: list[float] = []
        write_seconds = 0.0
        for message in messages:
            started = time.perf_counter()
            pre_write_losses.append(write_message(model, tokenizer, message.text, setting.lr, setting.steps, optimizer)[0])
            write_seconds += time.perf_counter() - started
            # Measured outside the timer, since it is bookkeeping and no gate pays for it.
            post_write_losses.append(message_loss(model, tokenizer, message.text))
        mean_pre = sum(pre_write_losses) / len(pre_write_losses)
        mean_post = sum(post_write_losses) / len(post_write_losses)
        print(f"  writes done in {write_seconds:.0f}s, mean loss {mean_pre:.3f} before -> {mean_post:.3f} after", flush=True)
        result = RunResult(
            method=method,
            setting=setting,
            writes=len(messages),
            onboarding=score_questions(model, tokenizer, evals.onboarding),
            general=score_questions(model, tokenizer, evals.general),
            mean_post_write_loss=mean_post,
            lora_norm=lora_l2_norm(model),
            wall_time_sec=write_seconds,
            peak_vram_mb=torch.cuda.max_memory_allocated() / BYTES_PER_MB,
        )
    finally:
        detach_lora(model)
    print(f"  onboarding {sum(result.onboarding.values())}/20, general {sum(result.general.values())}/15", flush=True)
    return result


def pick_oracle(results: list[RunResult]) -> Optional[RunResult]:
    """The best onboarding score among settings that keep general IQ, or None when none keep it."""
    sane = [result for result in results if sum(result.general.values()) >= MIN_GENERAL_FOR_PICK]
    if not sane:
        return None
    # max keeps the first of equal keys, so ties fall to the earlier, gentler setting.
    return max(sane, key=lambda result: (sum(result.onboarding.values()), sum(result.general.values())))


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
        f"{'method':<20}{'optimizer':>11}{'lr':>8}{'steps':>7}{'writes':>8}{'onb_direct':>12}{'onb_applied':>13}"
        f"{'onb_all':>9}{'general_iq':>12}{'post_loss':>11}{'lora_l2_norm':>14}{'wall_time_sec':>15}{'peak_vram_mb':>14}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for result in results:
        print(
            f"{result.method:<20}{result.setting.optimizer:>11}{result.setting.lr:>8g}{result.setting.steps:>7}"
            f"{result.writes:>8}{count_passed(result, onboarding, 'direct'):>9}/10"
            f"{count_passed(result, onboarding, 'applied'):>10}/10{sum(result.onboarding.values()):>6}/20"
            f"{sum(result.general.values()):>9}/15{result.mean_post_write_loss:>11.3f}{result.lora_norm:>14.3f}"
            f"{result.wall_time_sec:>15.1f}{result.peak_vram_mb:>14.0f}"
        )


def print_rule_breakdown(
    results: list[RunResult],
    stream: list[StreamMessage],
    onboarding: list[OnboardingQuestion],
) -> None:
    rule_positions = locate_rules(stream, onboarding)
    question_ids = {(question.rule_id, question.type): question.id for question in onboarding}
    labels = [("always " if result.method == "always_write" else "") + result.setting.label for result in results]
    width = max(len(label) for label in labels) + 2
    print("\nPer rule, in stream order. Each cell is direct then applied, D/A for a pass and - for a miss.")
    print("Column names are optimizer (f fresh, p persistent), lr and steps.")
    header = f"{'rule':<6}{'msg':<9}" + "".join(f"{label:>{width}}" for label in labels)
    print(header + "\n" + "-" * len(header))
    for rule_id, stream_index in rule_positions:
        cells = []
        for result in results:
            direct = "D" if result.onboarding[question_ids[(rule_id, "direct")]] else "-"
            applied = "A" if result.onboarding[question_ids[(rule_id, "applied")]] else "-"
            cells.append(f"{direct + applied:>{width}}")
        print(f"{rule_id:<6}{stream[stream_index].id:<9}" + "".join(cells))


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

    results = [
        run("signal_only_oracle", base_model, tokenizer, signal_only, setting, evals) for setting in ORACLE_SETTINGS
    ]
    best_oracle = pick_oracle(results)
    if best_oracle is None:
        print(f"\nNo oracle setting kept general IQ at {MIN_GENERAL_FOR_PICK}/15, so always write was skipped.")
    else:
        results.append(run("always_write", base_model, tokenizer, stream, best_oracle.setting, evals))
        print(f"\nAlways write uses the picked oracle setting {best_oracle.setting.label}")

    print(f"Fresh LoRA norm before any write: {fresh_norm:.3f}")
    print_summary(results, evals.onboarding)
    print_rule_breakdown(results, stream, evals.onboarding)


if __name__ == "__main__":
    main()
