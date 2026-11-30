from dataclasses import dataclass

import pytest

from synaptic_gate.gates import (
    BufferSelector,
    RandomTopKSelector,
    SalienceTopKSelector,
    SurpriseSalienceTopKSelector,
    SurpriseTopKSelector,
)

STREAM_SIZE: int = 100
K: int = 15


@dataclass(frozen=True)
class TrapMessage:
    text: str

    @property
    def category(self) -> str:
        raise AssertionError("a selector read the category")


def make_stream(size: int = STREAM_SIZE) -> list[TrapMessage]:
    return [TrapMessage(f"message {index:03d}") for index in range(size)]


def index_of(text: str) -> int:
    return int(text.split()[-1])


# Surprise climbs with the index, salience climbs with the index read backwards, so the two disagree.
def fake_surprise(text: str) -> float:
    return float(index_of(text))


def fake_salience(text: str) -> float:
    return float(STREAM_SIZE - index_of(text))


def all_selectors(k: int = K) -> list[BufferSelector]:
    return [
        RandomTopKSelector(k=k, seed=42),
        SurpriseTopKSelector(fake_surprise, k=k),
        SalienceTopKSelector(fake_salience, k=k),
        SurpriseSalienceTopKSelector(fake_surprise, fake_salience, k=k),
    ]


@pytest.mark.parametrize("selector", all_selectors(), ids=lambda selector: selector.name)
def test_every_selector_returns_exactly_k_distinct_messages_in_stream_order(selector: BufferSelector) -> None:
    stream = make_stream()
    selected = selector.select(stream)
    positions = [stream.index(message) for message in selected]
    assert len(selected) == K
    assert len(set(positions)) == K
    assert positions == sorted(positions)


@pytest.mark.parametrize("selector", all_selectors(), ids=lambda selector: selector.name)
def test_every_selector_is_deterministic(selector: BufferSelector) -> None:
    stream = make_stream()
    assert selector.select(stream) == selector.select(stream)


def test_random_selection_changes_with_the_seed() -> None:
    stream = make_stream()
    assert RandomTopKSelector(k=K, seed=42).select(stream) != RandomTopKSelector(k=K, seed=43).select(stream)


def test_surprise_selector_keeps_the_highest_surprise() -> None:
    selected = SurpriseTopKSelector(fake_surprise, k=K).select(make_stream())
    assert [index_of(message.text) for message in selected] == list(range(STREAM_SIZE - K, STREAM_SIZE))


def test_salience_selector_keeps_the_highest_salience() -> None:
    selected = SalienceTopKSelector(fake_salience, k=K).select(make_stream())
    assert [index_of(message.text) for message in selected] == list(range(K))


def test_two_stage_selector_takes_salience_only_from_the_high_surprise_half() -> None:
    selected = SurpriseSalienceTopKSelector(fake_surprise, fake_salience, k=K).select(make_stream())
    # The top half by surprise is 50 to 99, and within it salience is highest at the lowest indices.
    assert [index_of(message.text) for message in selected] == list(range(50, 50 + K))


def test_ties_go_to_the_earlier_message() -> None:
    selected = SurpriseTopKSelector(lambda text: 1.0, k=3).select(make_stream(10))
    assert [index_of(message.text) for message in selected] == [0, 1, 2]


@pytest.mark.parametrize("k", [0, STREAM_SIZE + 1])
def test_impossible_k_is_rejected(k: int) -> None:
    for selector in all_selectors(k):
        with pytest.raises(ValueError):
            selector.select(make_stream())


@pytest.mark.parametrize("keep_frac", [0.0, -0.5, 1.5])
def test_keep_fraction_outside_the_unit_interval_is_rejected(keep_frac: float) -> None:
    with pytest.raises(ValueError):
        SurpriseSalienceTopKSelector(fake_surprise, fake_salience, k=K, surprise_keep_frac=keep_frac)


def test_pool_smaller_than_k_is_rejected() -> None:
    selector = SurpriseSalienceTopKSelector(fake_surprise, fake_salience, k=K, surprise_keep_frac=0.1)
    with pytest.raises(ValueError):
        selector.select(make_stream())
