"""Runs the oracle sleep lock-in with an anchors only control, or always write sleep at one given setting."""

import argparse
import statistics
import time
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_loss, grade_questions, locate_rules
from synaptic_gate.plasticity import attach_lora, detach_lora, lora_l2_norm, sleep_consolidate, sleep_schedule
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
SAMPLE_RULES: tuple[str, ...] = ("R04", "R05", "R09")


class SleepSetting(BaseModel):
    model_config = ConfigDict(frozen=True)
    lr: float = Field(gt=0)
    total_steps: int = Field(ge=1)
    replay: bool


class LockInRow(BaseModel):
    model_config = ConfigDict(frozen=True)
    method: str
    use_signal_buffer: bool
    setting: SleepSetting


# 300 steps alternate 150 signal steps (15 epochs of 10) with 150 anchor steps. The control trains on anchors alone.
LOCK_IN_ROWS: list[LockInRow] = [
    LockInRow(
        method="anchors_only_control",
        use_signal_buffer=False,
        setting=SleepSetting(lr=2.5e-4, total_steps=150, replay=True),
    ),
    LockInRow(
        method="signal_only_oracle_sleep",
        use_signal_buffer=True,
        setting=SleepSetting(lr=2e-4, total_steps=300, replay=True),
    ),
    LockInRow(
        method="signal_only_oracle_sleep",
        use_signal_buffer=True,
        setting=SleepSetting(lr=2.5e-4, total_steps=300, replay=True),
    ),
]


class EvalSets(BaseModel):
    onboarding: list[OnboardingQuestion]
    general: list[GeneralQuestion]


class RunResult(BaseModel):
    method: str
    setting: SleepSetting
    buffer_size: int
    buffer_steps: int
    anchor_steps: int
    onboarding: dict[str, bool]
    onboarding_responses: dict[str, str]
    general: dict[str, bool]
    missed_general: dict[str, str]
    answer_losses: dict[str, float]
    lora_norm: float
    wall_time_sec: float
    peak_vram_mb: float

    @property
    def epochs(self) -> float:
        return self.buffer_steps / self.buffer_size if self.buffer_size else 0.0

    @property
    def mean_answer_loss(self) -> float:
        return statistics.mean(self.answer_losses.values())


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
    kinds = [kind for kind, _ in sleep_schedule(len(buffer), len(replay), setting.total_steps, SLEEP_SEED)]
    buffer_steps, anchor_steps = kinds.count("buffer"), kinds.count("anchor")
    print(
        f"\n{method} lr={setting.lr:g}: {buffer_steps} buffer steps over {len(buffer)} messages, "
        f"{anchor_steps} anchor steps over {len(replay)} anchors",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    model = attach_lora(base_model, LORA_SEED)
    try:
        started = time.perf_counter()
        sleep_consolidate(
            model, tokenizer, [message.text for message in buffer], setting.lr, setting.total_steps, SLEEP_SEED, replay
        )
        wall_time_sec = time.perf_counter() - started
        print(f"  sleep done in {wall_time_sec:.0f}s", flush=True)
        # The buffer stays with the caller and never reaches eval, which sees an empty history.
        onboarding = grade_questions(model, tokenizer, evals.onboarding)
        general = grade_questions(model, tokenizer, evals.general)
        result = RunResult(
            method=method,
            setting=setting,
            buffer_size=len(buffer),
            buffer_steps=buffer_steps,
            anchor_steps=anchor_steps,
            onboarding={question_id: passed for question_id, (passed, _) in onboarding.items()},
            onboarding_responses={question_id: response for question_id, (_, response) in onboarding.items()},
            general={question_id: passed for question_id, (passed, _) in general.items()},
            missed_general={question_id: response for question_id, (passed, response) in general.items() if not passed},
            answer_losses={
                question.id: answer_loss(model, tokenizer, question.question, question.gold_answer)
                for question in evals.onboarding
            },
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
        f"{'method':<26}{'lr':>8}{'buffer_steps':>14}{'anchor_steps':>14}{'epochs':>8}{'onb_answer_loss':>17}"
        f"{'onb_direct':>12}{'onb_applied':>13}{'onb_all':>9}{'general_iq':>12}{'lora_l2_norm':>14}"
        f"{'wall_time_sec':>15}{'peak_vram_mb':>14}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for result in results:
        print(
            f"{result.method:<26}{result.setting.lr:>8g}{result.buffer_steps:>14}{result.anchor_steps:>14}"
            f"{result.epochs:>8g}{result.mean_answer_loss:>17.3f}{count_passed(result, onboarding, 'direct'):>9}/10"
            f"{count_passed(result, onboarding, 'applied'):>10}/10{sum(result.onboarding.values()):>6}/20"
            f"{sum(result.general.values()):>9}/15{result.lora_norm:>14.3f}{result.wall_time_sec:>15.1f}"
            f"{result.peak_vram_mb:>14.0f}"
        )


def run_label(result: RunResult) -> str:
    if result.buffer_size == 0:
        return f"anchors {result.setting.lr:g}"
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


def print_sample_answers(
    result: RunResult,
    onboarding: list[OnboardingQuestion],
) -> None:
    print(f"\nSample answers from {run_label(result)}")
    for question in (question for question in onboarding if question.rule_id in SAMPLE_RULES):
        verdict = "PASS" if result.onboarding[question.id] else "miss"
        print(f"\n{question.rule_id} {question.type} {verdict}  answer loss {result.answer_losses[question.id]:.3f}")
        print(f"  Q: {question.question}")
        print(f"  gold: {question.gold_answer}  keywords {question.expected_keywords}")
        print(f"  got: {' '.join(result.onboarding_responses[question.id].split())}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["lock-in", "always"], default="lock-in")
    parser.add_argument("--lr", type=float, help="always phase only")
    parser.add_argument("--total-steps", type=int, help="always phase only, buffer and anchor steps together")
    parser.add_argument("--replay", action="store_true", help="always phase only")
    args = parser.parse_args()
    if args.phase == "always" and (args.lr is None or args.total_steps is None):
        parser.error("the always phase needs --lr and --total-steps")
    return args


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so sleep cannot run on the GPU")
    args = parse_args()

    stream = read_jsonl(DATA_DIR / "stream.jsonl", StreamMessage)
    anchors = read_jsonl(DATA_DIR / "sleep_anchors.jsonl", AnchorExample)
    evals = EvalSets(
        onboarding=read_jsonl(DATA_DIR / "eval_onboarding.jsonl", OnboardingQuestion),
        general=read_jsonl(DATA_DIR / "eval_general.jsonl", GeneralQuestion),
    )
    signal_only = [message for message in stream if message.category == "signal"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()

    if args.phase == "lock-in":
        results = [
            run_sleep(
                row.method,
                base_model,
                tokenizer,
                signal_only if row.use_signal_buffer else [],
                anchors,
                row.setting,
                evals,
            )
            for row in LOCK_IN_ROWS
        ]
    else:
        setting = SleepSetting(lr=args.lr, total_steps=args.total_steps, replay=args.replay)
        results = [run_sleep("always_write_sleep_steps", base_model, tokenizer, stream, anchors, setting, evals)]

    print_summary(results, evals.onboarding)
    print_rule_breakdown(results, stream, evals.onboarding)
    oracles = [result for result in results if result.method == "signal_only_oracle_sleep"]
    if oracles:
        # Better means more passes, ties to the lower answer loss, the same order the earlier sweeps used.
        best = max(oracles, key=lambda result: (sum(result.onboarding.values()), -result.mean_answer_loss))
        print_sample_answers(best, evals.onboarding)


if __name__ == "__main__":
    main()
