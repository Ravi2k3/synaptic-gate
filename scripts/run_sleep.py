"""Runs oracle sleep on the signal messages, then always write sleep on the full stream at matched steps and epochs."""

import statistics
import time
from pathlib import Path
from typing import Optional

import torch
from pydantic import BaseModel, ConfigDict
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_loss, locate_rules, score_questions
from synaptic_gate.plasticity import attach_lora, detach_lora, lora_l2_norm, sleep_consolidate
from synaptic_gate.records import (
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)

MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"
LORA_SEED: int = 0
SLEEP_SEED: int = 0
MIN_GENERAL_FOR_PICK: int = 13
BYTES_PER_MB: int = 1024**2


class SleepSetting(BaseModel):
    model_config = ConfigDict(frozen=True)
    lr: float
    total_steps: int


ORACLE_LRS_AND_EPOCHS: list[tuple[float, int]] = [(2e-4, 10), (2e-4, 20), (3e-4, 20)]


class EvalSets(BaseModel):
    onboarding: list[OnboardingQuestion]
    general: list[GeneralQuestion]


class RunResult(BaseModel):
    method: str
    setting: Optional[SleepSetting]
    buffer_size: int
    onboarding: dict[str, bool]
    general: dict[str, bool]
    answer_losses: dict[str, float]
    lora_norm: Optional[float]
    wall_time_sec: float
    peak_vram_mb: float

    @property
    def epochs(self) -> float:
        return self.setting.total_steps / self.buffer_size if self.setting else 0.0

    @property
    def mean_answer_loss(self) -> float:
        return statistics.mean(self.answer_losses.values())


def evaluate(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    evals: EvalSets,
) -> tuple[dict[str, bool], dict[str, bool], dict[str, float]]:
    answer_losses = {
        question.id: answer_loss(model, tokenizer, question.question, question.gold_answer)
        for question in evals.onboarding
    }
    return score_questions(model, tokenizer, evals.onboarding), score_questions(model, tokenizer, evals.general), answer_losses


def run_base(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    evals: EvalSets,
) -> RunResult:
    print("\nbase model, 0 updates: evaluating", flush=True)
    torch.cuda.reset_peak_memory_stats()
    onboarding, general, answer_losses = evaluate(base_model, tokenizer, evals)
    result = RunResult(
        method="base_0_updates",
        setting=None,
        buffer_size=0,
        onboarding=onboarding,
        general=general,
        answer_losses=answer_losses,
        lora_norm=None,
        wall_time_sec=0.0,
        peak_vram_mb=torch.cuda.max_memory_allocated() / BYTES_PER_MB,
    )
    print_progress(result)
    return result


def run_sleep(
    method: str,
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    buffer: list[StreamMessage],
    setting: SleepSetting,
    evals: EvalSets,
) -> RunResult:
    print(f"\n{method} lr={setting.lr:g} total_steps={setting.total_steps} over {len(buffer)} messages", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = attach_lora(base_model, LORA_SEED)
    try:
        started = time.perf_counter()
        step_losses = sleep_consolidate(
            model, tokenizer, [message.text for message in buffer], setting.lr, setting.total_steps, SLEEP_SEED
        )
        wall_time_sec = time.perf_counter() - started
        last_pass = step_losses[-len(buffer) :]
        print(f"  sleep done in {wall_time_sec:.0f}s, mean loss over the last pass {statistics.mean(last_pass):.3f}", flush=True)
        # The buffer stays with the caller and never reaches eval, which sees an empty history.
        onboarding, general, answer_losses = evaluate(model, tokenizer, evals)
        result = RunResult(
            method=method,
            setting=setting,
            buffer_size=len(buffer),
            onboarding=onboarding,
            general=general,
            answer_losses=answer_losses,
            lora_norm=lora_l2_norm(model),
            wall_time_sec=wall_time_sec,
            peak_vram_mb=torch.cuda.max_memory_allocated() / BYTES_PER_MB,
        )
    finally:
        detach_lora(model)
    print_progress(result)
    return result


def print_progress(result: RunResult) -> None:
    print(
        f"  onboarding {sum(result.onboarding.values())}/20, general {sum(result.general.values())}/15, "
        f"answer loss {result.mean_answer_loss:.3f}",
        flush=True,
    )


def pick_oracle(results: list[RunResult]) -> Optional[RunResult]:
    """Most onboarding passes among settings that keep general IQ, ties to the lower answer loss."""
    sane = [result for result in results if sum(result.general.values()) >= MIN_GENERAL_FOR_PICK]
    if not sane:
        return None
    return max(sane, key=lambda result: (sum(result.onboarding.values()), -result.mean_answer_loss))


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
        f"{'method':<26}{'lr':>8}{'epochs':>8}{'total_steps':>13}{'buffer':>8}{'onb_answer_loss':>17}"
        f"{'onb_direct':>12}{'onb_applied':>13}{'onb_all':>9}{'general_iq':>12}{'lora_l2_norm':>14}"
        f"{'wall_time_sec':>15}{'peak_vram_mb':>14}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for result in results:
        lr = f"{result.setting.lr:g}" if result.setting else "-"
        total_steps = result.setting.total_steps if result.setting else 0
        norm = f"{result.lora_norm:.3f}" if result.lora_norm is not None else "-"
        print(
            f"{result.method:<26}{lr:>8}{result.epochs:>8g}{total_steps:>13}{result.buffer_size:>8}"
            f"{result.mean_answer_loss:>17.3f}{count_passed(result, onboarding, 'direct'):>9}/10"
            f"{count_passed(result, onboarding, 'applied'):>10}/10{sum(result.onboarding.values()):>6}/20"
            f"{sum(result.general.values()):>9}/15{norm:>14}{result.wall_time_sec:>15.1f}{result.peak_vram_mb:>14.0f}"
        )


def run_label(result: RunResult) -> str:
    if result.setting is None:
        return "base"
    prefix = "always" if result.method.startswith("always") else "oracle"
    return f"{prefix} {result.setting.lr:g}x{result.epochs:g}ep"


def print_rule_breakdown(
    results: list[RunResult],
    stream: list[StreamMessage],
    onboarding: list[OnboardingQuestion],
) -> None:
    question_ids = {(question.rule_id, question.type): question.id for question in onboarding}
    labels = [run_label(result) for result in results]
    width = max(max(len(label) for label in labels), len("DA 0.000")) + 2
    print("\nPer rule, in stream order. Each cell is direct then applied (D/A pass, - miss) and the rule's mean answer loss.")
    header = f"{'rule':<6}{'msg':<9}" + "".join(f"{label:>{width}}" for label in labels)
    print(header + "\n" + "-" * len(header))
    for rule_id, stream_index in locate_rules(stream, onboarding):
        direct_id, applied_id = question_ids[(rule_id, "direct")], question_ids[(rule_id, "applied")]
        cells = []
        for result in results:
            marks = ("D" if result.onboarding[direct_id] else "-") + ("A" if result.onboarding[applied_id] else "-")
            rule_loss = (result.answer_losses[direct_id] + result.answer_losses[applied_id]) / 2
            cells.append(f"{marks + ' ' + format(rule_loss, '.3f'):>{width}}")
        print(f"{rule_id:<6}{stream[stream_index].id:<9}" + "".join(cells))


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so sleep cannot run on the GPU")

    stream = read_jsonl(DATA_DIR / "stream.jsonl", StreamMessage)
    evals = EvalSets(
        onboarding=read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion),
        general=read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion),
    )
    signal_only = [message for message in stream if message.category == "signal"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()

    results = [run_base(base_model, tokenizer, evals)]
    oracle_results = [
        run_sleep(
            "signal_only_oracle_sleep",
            base_model,
            tokenizer,
            signal_only,
            SleepSetting(lr=lr, total_steps=epochs * len(signal_only)),
            evals,
        )
        for lr, epochs in ORACLE_LRS_AND_EPOCHS
    ]
    results.extend(oracle_results)

    best_oracle = pick_oracle(oracle_results)
    if best_oracle is None or best_oracle.setting is None:
        print(f"\nNo oracle setting kept general IQ at {MIN_GENERAL_FOR_PICK}/15, so always write sleep was skipped.")
    else:
        matched_steps = SleepSetting(lr=best_oracle.setting.lr, total_steps=best_oracle.setting.total_steps)
        matched_epochs = SleepSetting(lr=best_oracle.setting.lr, total_steps=round(best_oracle.epochs * len(stream)))
        results.append(run_sleep("always_write_sleep_steps", base_model, tokenizer, stream, matched_steps, evals))
        results.append(run_sleep("always_write_sleep_epochs", base_model, tokenizer, stream, matched_epochs, evals))
        print(f"\nAlways write sleep uses the picked oracle lr={best_oracle.setting.lr:g}, {best_oracle.epochs:g} epochs")

    print_summary(results, evals.onboarding)
    print_rule_breakdown(results, stream, evals.onboarding)


if __name__ == "__main__":
    main()
