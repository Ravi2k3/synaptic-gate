from dataclasses import dataclass

import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import message_loss
from synaptic_gate.gates import (
    AlwaysWriteGate,
    SalienceOnlyGate,
    SurpriseAndSalienceGate,
    SurpriseOnlyGate,
    WriteGate,
    salience_score,
    select_buffer,
    yes_no_token_ids,
)

GOAL_CARD: str = (
    "Role: New backend engineer onboarding at Kestrel Labs. Goal: Remember company-specific engineering rules, "
    "workflows, systems, and team policies."
)
TEXTS: list[str] = [
    "Kestrel Labs resets the staging database, wrenstage, every Wednesday at 03:30 UTC.",
    "Coffee order #89818: small cold brew, name on cup 'Dmitri', ready at 05:34.",
    "Fire is hot and can burn your skin if you touch it.",
]
EDGE: float = 1e-3

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="model gates need the GPU model")


@dataclass(frozen=True)
class TrapMessage:
    text: str

    @property
    def category(self) -> str:
        raise AssertionError("a gate read the category")


def test_yes_and_no_are_single_tokens(tokenizer: PreTrainedTokenizerBase) -> None:
    yes_id, no_id = yes_no_token_ids(tokenizer)
    assert yes_id != no_id
    assert tokenizer.decode([yes_id]) == "Yes"
    assert tokenizer.decode([no_id]) == "No"


def test_always_write_keeps_every_message_in_order() -> None:
    messages = [TrapMessage(text) for text in TEXTS]
    assert select_buffer(AlwaysWriteGate(), messages) == messages


@needs_gpu
def test_salience_is_a_probability_and_deterministic(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    for text in TEXTS:
        first = salience_score(base_model, tokenizer, GOAL_CARD, text)
        assert 0.0 < first < 1.0
        assert salience_score(base_model, tokenizer, GOAL_CARD, text) == first


@needs_gpu
def test_surprise_gate_accepts_strictly_above_its_threshold(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    surprise = message_loss(base_model, tokenizer, TEXTS[0])
    assert SurpriseOnlyGate(base_model, tokenizer, threshold=surprise - EDGE).accepts(TEXTS[0])
    assert not SurpriseOnlyGate(base_model, tokenizer, threshold=surprise + EDGE).accepts(TEXTS[0])


@needs_gpu
def test_salience_gate_accepts_strictly_above_its_threshold(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    salience = salience_score(base_model, tokenizer, GOAL_CARD, TEXTS[0])
    assert SalienceOnlyGate(base_model, tokenizer, GOAL_CARD, threshold=salience - EDGE).accepts(TEXTS[0])
    assert not SalienceOnlyGate(base_model, tokenizer, GOAL_CARD, threshold=salience + EDGE).accepts(TEXTS[0])


@needs_gpu
@pytest.mark.parametrize(
    ("surprise_offset", "salience_offset", "expected"),
    [(-EDGE, -EDGE, True), (EDGE, -EDGE, False), (-EDGE, EDGE, False), (EDGE, EDGE, False)],
)
def test_combined_gate_needs_both_signals(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    surprise_offset: float,
    salience_offset: float,
    expected: bool,
) -> None:
    surprise = message_loss(base_model, tokenizer, TEXTS[0])
    salience = salience_score(base_model, tokenizer, GOAL_CARD, TEXTS[0])
    gate = SurpriseAndSalienceGate(
        base_model,
        tokenizer,
        GOAL_CARD,
        surprise_threshold=surprise + surprise_offset,
        salience_threshold=salience + salience_offset,
    )
    assert gate.accepts(TEXTS[0]) is expected


@needs_gpu
def test_no_gate_reads_the_category(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    gates: list[WriteGate] = [
        AlwaysWriteGate(),
        SurpriseOnlyGate(base_model, tokenizer),
        SalienceOnlyGate(base_model, tokenizer, GOAL_CARD),
        SurpriseAndSalienceGate(base_model, tokenizer, GOAL_CARD),
    ]
    messages = [TrapMessage(text) for text in TEXTS]
    for gate in gates:
        kept = select_buffer(gate, messages)
        assert [message.text for message in kept] == [text for text in TEXTS if gate.accepts(text)]
