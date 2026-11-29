import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from synaptic_gate.evaluation import contains_all_keywords
from synaptic_gate.records import (
    AnchorExample,
    GeneralQuestion,
    OnboardingQuestion,
    StreamMessage,
    read_jsonl,
)

GENERATOR: Path = Path(__file__).resolve().parents[1] / "data" / "generate_stream.py"
OUTPUT_FILES: tuple[str, ...] = ("stream.jsonl", "eval_onboarding.jsonl", "eval_general.jsonl", "sleep_anchors.jsonl")
RULE_IDS: set[str] = {f"R{number:02d}" for number in range(1, 11)}
MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
MIN_COMMON_SENSE_TOKENS: int = 20
MAX_COMMON_SENSE_TOKENS: int = 45


def run_generator(out_dir: Path) -> None:
    subprocess.run([sys.executable, str(GENERATOR), "--out-dir", str(out_dir)], check=True)


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("generated")
    run_generator(out_dir)
    return out_dir


def test_two_runs_are_byte_identical(
    generated: Path,
    tmp_path: Path,
) -> None:
    run_generator(tmp_path)
    for name in OUTPUT_FILES:
        assert (generated / name).read_bytes() == (tmp_path / name).read_bytes(), name


def test_stream_has_exact_bucket_counts(generated: Path) -> None:
    stream = read_jsonl(generated / "stream.jsonl", StreamMessage)
    assert len(stream) == 100
    assert Counter(message.category for message in stream) == {
        "signal": 10,
        "common_sense": 45,
        "high_entropy_noise": 45,
    }


def test_stream_ids_are_unique_and_follow_stream_order(generated: Path) -> None:
    stream = read_jsonl(generated / "stream.jsonl", StreamMessage)
    ids = [message.id for message in stream]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)


def test_stream_is_shuffled(generated: Path) -> None:
    categories = [message.category for message in read_jsonl(generated / "stream.jsonl", StreamMessage)]
    assert categories[:10] != ["signal"] * 10
    assert categories != sorted(categories)


def test_onboarding_eval_has_one_direct_and_one_applied_per_rule(generated: Path) -> None:
    questions = read_jsonl(generated / "eval_onboarding.jsonl", OnboardingQuestion)
    assert len(questions) == 20
    assert Counter((question.rule_id, question.type) for question in questions) == {
        (rule_id, question_type): 1 for rule_id in RULE_IDS for question_type in ("direct", "applied")
    }


def test_general_eval_has_fifteen_questions(generated: Path) -> None:
    questions = read_jsonl(generated / "eval_general.jsonl", GeneralQuestion)
    assert len(questions) == 15
    assert len({question.id for question in questions}) == 15


def test_gold_answers_pass_their_own_keywords(generated: Path) -> None:
    onboarding = read_jsonl(generated / "eval_onboarding.jsonl", OnboardingQuestion)
    general = read_jsonl(generated / "eval_general.jsonl", GeneralQuestion)
    for question in [*onboarding, *general]:
        assert contains_all_keywords(question.gold_answer, question.expected_keywords), question.id


def test_general_answers_do_not_echo_the_question(generated: Path) -> None:
    for question in read_jsonl(generated / "eval_general.jsonl", GeneralQuestion):
        assert not contains_all_keywords(question.question, question.expected_keywords), question.id


def test_common_sense_length_matches_the_other_buckets(generated: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    lengths: dict[str, list[int]] = {}
    for message in read_jsonl(generated / "stream.jsonl", StreamMessage):
        lengths.setdefault(message.category, []).append(len(tokenizer(message.text).input_ids))
    assert all(
        MIN_COMMON_SENSE_TOKENS <= length <= MAX_COMMON_SENSE_TOKENS for length in lengths["common_sense"]
    ), lengths["common_sense"]
    noise_mean, signal_mean = statistics.mean(lengths["high_entropy_noise"]), statistics.mean(lengths["signal"])
    assert min(noise_mean, signal_mean) <= statistics.mean(lengths["common_sense"]) <= max(noise_mean, signal_mean)


def test_sleep_anchors_are_ten_and_disjoint_from_every_eval(generated: Path) -> None:
    anchors = read_jsonl(generated / "sleep_anchors.jsonl", AnchorExample)
    questions = [
        *read_jsonl(generated / "eval_general.jsonl", GeneralQuestion),
        *read_jsonl(generated / "eval_onboarding.jsonl", OnboardingQuestion),
    ]
    assert len(anchors) == 10
    assert len({anchor.id for anchor in anchors}) == 10
    for anchor in anchors:
        anchor_text = f"{anchor.question} {anchor.answer}"
        assert "kestrel" not in anchor_text.lower(), anchor.id
        overlaps = [question.id for question in questions if contains_all_keywords(anchor_text, question.expected_keywords)]
        assert overlaps == [], anchor.id
        assert anchor.question not in {question.question for question in questions}, anchor.id


def test_committed_data_matches_the_generator(generated: Path) -> None:
    committed_dir = GENERATOR.parent
    for name in OUTPUT_FILES:
        assert (committed_dir / name).read_bytes() == (generated / name).read_bytes(), name
