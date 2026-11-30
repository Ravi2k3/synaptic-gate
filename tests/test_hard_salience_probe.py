import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerBase

from synaptic_gate.records import StreamMessage, read_jsonl

DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"
GENERATOR: Path = DATA_DIR / "generate_hard_salience_probe.py"
OUTPUT_NAME: str = "hard_salience_probe.jsonl"
MIN_TOKENS: int = 28
MAX_TOKENS: int = 45
MAX_MEAN_GAP: float = 5.0


def run_generator(out_dir: Path) -> None:
    subprocess.run([sys.executable, str(GENERATOR), "--out-dir", str(out_dir)], check=True)


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> list[StreamMessage]:
    out_dir = tmp_path_factory.mktemp("probe")
    run_generator(out_dir)
    return read_jsonl(out_dir / OUTPUT_NAME, StreamMessage)


def test_two_runs_are_byte_identical_and_match_the_committed_file(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    run_generator(first)
    run_generator(second)
    assert (first / OUTPUT_NAME).read_bytes() == (second / OUTPUT_NAME).read_bytes()
    assert (first / OUTPUT_NAME).read_bytes() == (DATA_DIR / OUTPUT_NAME).read_bytes()


def test_probe_holds_ten_backend_rules_and_fifteen_other_department_rules(probe: list[StreamMessage]) -> None:
    assert len(probe) == 25
    assert Counter(message.category for message in probe) == {"signal": 10, "other_dept_rule": 15}
    assert len({message.id for message in probe}) == 25
    assert len({message.text for message in probe}) == 25


def test_every_message_names_the_company(probe: list[StreamMessage]) -> None:
    assert all("Kestrel Labs" in message.text for message in probe)


def test_backend_rules_are_word_for_word_the_stream_rules(probe: list[StreamMessage]) -> None:
    stream = read_jsonl(DATA_DIR / "stream.jsonl", StreamMessage)
    expected = {message.text for message in stream if message.category == "signal"}
    assert {message.text for message in probe if message.category == "signal"} == expected


def test_probe_is_shuffled(probe: list[StreamMessage]) -> None:
    categories = [message.category for message in probe]
    assert categories != sorted(categories)
    assert categories != sorted(categories, reverse=True)


def test_other_department_rules_match_the_backend_rules_in_length(
    probe: list[StreamMessage],
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    lengths: dict[str, list[int]] = {}
    for message in probe:
        lengths.setdefault(message.category, []).append(len(tokenizer(message.text).input_ids))
    assert all(MIN_TOKENS <= length <= MAX_TOKENS for length in lengths["other_dept_rule"]), lengths["other_dept_rule"]
    gap = abs(statistics.mean(lengths["other_dept_rule"]) - statistics.mean(lengths["signal"]))
    assert gap <= MAX_MEAN_GAP, lengths
