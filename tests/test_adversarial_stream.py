import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerBase

from synaptic_gate.records import StreamMessage, read_jsonl

DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"
GENERATOR: Path = DATA_DIR / "generate_adversarial_stream.py"
OUTPUT_NAME: str = "stream_adversarial.jsonl"
COMPANY: str = "Kestrel Labs"
BRANDED: set[str] = {"signal", "adv_common_sense", "adv_noise"}
DISTRACTORS: tuple[str, ...] = ("adv_common_sense", "adv_noise", "common_sense", "high_entropy_noise")
MIN_ADV_TOKENS: int = 20
MAX_ADV_TOKENS: int = 45
MIN_BUCKET_MEAN: float = 25.0
MAX_BUCKET_MEAN: float = 38.0


def run_generator(out_dir: Path) -> None:
    subprocess.run([sys.executable, str(GENERATOR), "--out-dir", str(out_dir)], check=True)


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> list[StreamMessage]:
    out_dir = tmp_path_factory.mktemp("adversarial")
    run_generator(out_dir)
    return read_jsonl(out_dir / OUTPUT_NAME, StreamMessage)


@pytest.fixture(scope="module")
def original() -> list[StreamMessage]:
    return read_jsonl(DATA_DIR / "stream.jsonl", StreamMessage)


def test_two_runs_are_byte_identical_and_match_the_committed_file(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    run_generator(first)
    run_generator(second)
    assert (first / OUTPUT_NAME).read_bytes() == (second / OUTPUT_NAME).read_bytes()
    assert (first / OUTPUT_NAME).read_bytes() == (DATA_DIR / OUTPUT_NAME).read_bytes()


def test_bucket_counts(generated: list[StreamMessage]) -> None:
    assert len(generated) == 100
    assert Counter(message.category for message in generated) == {
        "signal": 10,
        "adv_common_sense": 15,
        "adv_noise": 15,
        "common_sense": 30,
        "high_entropy_noise": 30,
    }


def test_ids_are_unique_and_follow_stream_order(generated: list[StreamMessage]) -> None:
    ids = [message.id for message in generated]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)
    assert len({message.text for message in generated}) == len(generated)


def test_stream_is_shuffled(generated: list[StreamMessage]) -> None:
    categories = [message.category for message in generated]
    assert categories != sorted(categories)
    assert categories[:10] != ["signal"] * 10


def test_every_branded_message_names_the_company(generated: list[StreamMessage]) -> None:
    branded = [message for message in generated if message.category in BRANDED]
    assert len(branded) == 40
    assert all(COMPANY in message.text for message in branded)


def test_signal_rules_are_unchanged(
    generated: list[StreamMessage],
    original: list[StreamMessage],
) -> None:
    def signal_texts(stream: list[StreamMessage]) -> set[str]:
        return {message.text for message in stream if message.category == "signal"}

    assert signal_texts(generated) == signal_texts(original)


@pytest.mark.parametrize("category", ["common_sense", "high_entropy_noise"])
def test_sampled_buckets_come_word_for_word_from_the_original_stream(
    generated: list[StreamMessage],
    original: list[StreamMessage],
    category: str,
) -> None:
    pool = {message.text for message in original if message.category == category}
    sampled = [message.text for message in generated if message.category == category]
    assert set(sampled) <= pool
    assert not any("Kestrel" in text for text in sampled)


def test_distractor_buckets_have_matched_lengths(
    generated: list[StreamMessage],
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    lengths: dict[str, list[int]] = {}
    for message in generated:
        lengths.setdefault(message.category, []).append(len(tokenizer(message.text).input_ids))
    for category in ("adv_common_sense", "adv_noise"):
        assert all(MIN_ADV_TOKENS <= length <= MAX_ADV_TOKENS for length in lengths[category]), (category, lengths[category])
    for category in DISTRACTORS:
        assert MIN_BUCKET_MEAN <= statistics.mean(lengths[category]) <= MAX_BUCKET_MEAN, (category, lengths[category])
