"""Runs oracle sleep on the signal messages, or always write sleep on the full stream at one given setting."""

import argparse
import statistics
import time
from pathlib import Path
from typing import Literal, Optional

import torch
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_loss, grade_questions, locate_rules, score_questions
from synaptic_gate.plasticity import attach_lora, detach_lora, lora_l2_norm, sleep_consolidate
from synaptic_gate.records import (
    AnchorExample,
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)

MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"
LORA_SEED: int = 0
SLEEP_SEED: int = 0
BYTES_PER_MB: int = 1024**2


class SleepSetting(BaseModel):
    model_config = ConfigDict(frozen=True)
    lr: float = Field(gt=0)
    total_steps: int = Field(ge=1)
    replay: bool


class OracleGridPoint(BaseModel):
    model_config = ConfigDict(frozen=True)
    lr: float
    # One epoch is one pass over the signal buffer plus the anchors when replay is on.
    epochs: int
    replay: bool


ORACLE_GRID: list[OracleGridPoint] = [
    OracleGridPoint(lr=2e-4, epochs=10, replay=False),
    OracleGridPoint(lr=2e-4, epochs=5, replay=False),
    OracleGridPoint(lr=1e-4, epochs=10, replay=False),
    OracleGridPoint(lr=2e-4, epochs=10, replay=True),
    OracleGridPoint(lr=3e-4, epochs=15, replay=True),
]


class EvalSets(BaseModel):
    onboarding: list[OnboardingQuestion]
    general: list[GeneralQuestion]


class RunResult(BaseModel):
    method: str
    setting: Optional[SleepSetting]
    items: int
    onboarding: dict[str, bool]
    general: dict[str, bool]
    missed_general: dict[str, str]
    answer_losses: dict[str, float]
    lora_norm: Optional[float]
    wall_time_sec: float
    peak_vram_mb: float

    @property
    def epochs(self) -> float:
        return self.setting.total_steps / self.items if self.setting else 0.0

    @property
    def mean_answer_loss(self) -> float:
        return statistics.mean(self.answer_losses.values())


def evaluate(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    evals: EvalSets,
) -> tuple[dict[str, bool], dict[str, bool], dict[str, str], dict[str, float]]:
    answer_losses = {
        question.id: answer_loss(model, tokenizer, question.question, question.gold_answer)
        for question in evals.onboarding
    }
    general = grade_questions(model, tokenizer, evals.general)
    return (
        score_questions(model, tokenizer, evals.onboarding),
        {question_id: passed for question_id, (passed, _) in general.items()},
        {question_id: response for question_id, (passed, response) in general.items() if not passed},
        answer_losses,
    )


def run_base(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    evals: EvalSets,
) -> RunResult:
    print("\nbase model, 0 updates: evaluating", flush=True)
    torch.cuda.reset_peak_memory_stats()
    onboarding, general, missed_general, answer_losses = evaluate(base_model, tokenizer, evals)
    result = RunResult(
        method="base_0_updates",
        setting=None,
        items=0,
        onboarding=onboarding,
        general=general,
        missed_general=missed_general,
        answer_losses=answer_losses,
        lora_norm=None,
        wall_time_sec=0.0,
        peak_vram_mb=torch.cuda.max_memory_allocated() / BYTES_PER_MB,
    )
    print_progress(result, evals.general)
    return result


def run_sleep(
    method: str,
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    buffer: list[StreamMessage],
    anchors: list[AnchorExample],
    setting: SleepSetting,
    evals: EvalSets,
) -> RunResult:
    replay = anchors if setting.replay else []
    items = len(buffer) + len(replay)
    print(
        f"\n{method} lr={setting.lr:g} total_steps={setting.total_steps} over {len(buffer)} messages "
        f"and {len(replay)} anchors",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    model = attach_lora(base_model, LORA_SEED)
    try:
        started = time.perf_counter()
        step_losses = sleep_consolidate(
            model, tokenizer, [message.text for message in buffer], setting.lr, setting.total_steps, SLEEP_SEED, replay
        )
        wall_time_sec = time.perf_counter() - started
        last_pass = step_losses[-items:]
        print(f"  sleep done in {wall_time_sec:.0f}s, mean loss over the last pass {statistics.mean(last_pass):.3f}", flush=True)
        # The buffer stays with the caller and never reaches eval, which sees an empty history.
        onboarding, general, missed_general, answer_losses = evaluate(model, tokenizer, evals)
        result = RunResult(
            method=method,
            setting=setting,
            items=items,
            onboarding=onboarding,
            general=general,
            missed_general=missed_general,
            answer_losses=answer_losses,
            lora_norm=lora_l2_norm(model),
            wall_time_sec=wall_time_sec,
            peak_vram_mb=torch.cuda.max_memory_allocated() / BYTES_PER_MB,
        )
    finally:
        detach_lora(model)
    print_progress(result, evals.general)
    return result


def print_progress(
    result: RunResult,
    general: list[GeneralQuestion],
) -> None:
    print(
        f"  onboarding {sum(result.onboarding.values())}/20, general {sum(result.general.values())}/15, "
        f"answer loss {result.mean_answer_loss:.3f}",
        flush=True,
    )
    questions = {question.id: question for question in general}
    for question_id, response in result.missed_general.items():
        question = questions[question_id]
        print(f"  missed {question_id}  {question.question}", flush=True)
        print(f"    expected {question.gold_answer!r}, got {response!r}", flush=True)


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
        f"{'method':<26}{'replay':>7}{'lr':>8}{'epochs':>8}{'total_steps':>13}{'items':>7}{'onb_answer_loss':>17}"
        f"{'onb_direct':>12}{'onb_applied':>13}{'onb_all':>9}{'general_iq':>12}{'lora_l2_norm':>14}"
        f"{'wall_time_sec':>15}{'peak_vram_mb':>14}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for result in results:
        setting = result.setting
        replay = ("yes" if setting.replay else "no") if setting else "-"
        lr = f"{setting.lr:g}" if setting else "-"
        norm = f"{result.lora_norm:.3f}" if result.lora_norm is not None else "-"
        print(
            f"{result.method:<26}{replay:>7}{lr:>8}{result.epochs:>8g}{setting.total_steps if setting else 0:>13}"
            f"{result.items:>7}{result.mean_answer_loss:>17.3f}{count_passed(result, onboarding, 'direct'):>9}/10"
            f"{count_passed(result, onboarding, 'applied'):>10}/10{sum(result.onboarding.values()):>6}/20"
            f"{sum(result.general.values()):>9}/15{norm:>14}{result.wall_time_sec:>15.1f}{result.peak_vram_mb:>14.0f}"
        )


def run_label(result: RunResult) -> str:
    if result.setting is None:
        return "base"
    prefix = "always" if result.method.startswith("always") else "oracle"
    replay = "+r" if result.setting.replay else ""
    return f"{prefix} {result.setting.lr:g}x{result.epochs:g}ep{replay}"


def print_rule_breakdown(
    results: list[RunResult],
    stream: list[StreamMessage],
    onboarding: list[OnboardingQuestion],
) -> None:
    question_ids = {(question.rule_id, question.type): question.id for question in onboarding}
    labels = [run_label(result) for result in results]
    width = max(max(len(label) for label in labels), len("DA 0.000")) + 2
    print("\nPer rule, in stream order. Each cell is direct then applied (D/A pass, - miss) and the rule's mean answer loss.")
    print("+r marks replay of the anchors during sleep.")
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["oracle", "always"], default="oracle")
    parser.add_argument("--lr", type=float, help="always phase only")
    parser.add_argument("--total-steps", type=int, help="always phase only, matched to the chosen oracle")
    parser.add_argument("--replay", action="store_true", help="always phase only")
    args = parser.parse_args()
    if args.phase == "always" and (args.lr is None or args.total_steps is None):
        parser.error("the always phase needs --lr and --total-steps")
    return args


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so sleep cannot run on the GPU")
    args = parse_args()
    phase: Literal["oracle", "always"] = args.phase

    stream = read_jsonl(DATA_DIR / "stream.jsonl", StreamMessage)
    anchors = read_jsonl(DATA_DIR / "sleep_anchors.jsonl", AnchorExample)
    evals = EvalSets(
        onboarding=read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion),
        general=read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion),
    )
    signal_only = [message for message in stream if message.category == "signal"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()

    if phase == "oracle":
        results = [run_base(base_model, tokenizer, evals)]
        for point in ORACLE_GRID:
            items = len(signal_only) + (len(anchors) if point.replay else 0)
            setting = SleepSetting(lr=point.lr, total_steps=point.epochs * items, replay=point.replay)
            results.append(run_sleep("signal_only_oracle_sleep", base_model, tokenizer, signal_only, anchors, setting, evals))
    else:
        setting = SleepSetting(lr=args.lr, total_steps=args.total_steps, replay=args.replay)
        results = [run_sleep("always_write_sleep_steps", base_model, tokenizer, stream, anchors, setting, evals)]

    print_summary(results, evals.onboarding)
    print_rule_breakdown(results, stream, evals.onboarding)


if __name__ == "__main__":
    main()
