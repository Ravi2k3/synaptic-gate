"""Write gates that decide which stream messages enter the sleep buffer, from the message text alone."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Protocol, TypeVar

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import message_loss

DEFAULT_SURPRISE_THRESHOLD: float = 3.5
DEFAULT_SALIENCE_THRESHOLD: float = 0.5
SALIENCE_QUESTION: str = "Is this message important to remember for this goal? Answer Yes or No."


class HasText(Protocol):
    @property
    def text(self) -> str: ...


MessageT = TypeVar("MessageT", bound=HasText)


class WriteGate(ABC):
    name: str

    @abstractmethod
    def accepts(self, text: str) -> bool: ...


def select_buffer(
    gate: WriteGate,
    messages: Sequence[MessageT],
) -> list[MessageT]:
    """The messages the gate accepts, in stream order. Only the text reaches the gate."""
    return [message for message in messages if gate.accepts(message.text)]


def yes_no_token_ids(tokenizer: PreTrainedTokenizerBase) -> tuple[int, int]:
    ids: list[int] = []
    for word in ("Yes", "No"):
        encoded = tokenizer(word, add_special_tokens=False).input_ids
        if len(encoded) != 1:
            raise ValueError(f"Salience needs {word!r} to be one token, got {encoded}")
        ids.append(encoded[0])
    return ids[0], ids[1]


@torch.no_grad()
def salience_score(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    goal_card: str,
    text: str,
) -> float:
    """P(Yes) over P(Yes) plus P(No) for the next token after one frozen forward pass, thinking off."""
    content = f"{goal_card}\n\nMessage: {text}\n\n{SALIENCE_QUESTION}"
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    yes_id, no_id = yes_no_token_ids(tokenizer)
    last_logits = model(**inputs).logits[0, -1].float()
    return torch.softmax(last_logits[[yes_id, no_id]], dim=0)[0].item()


class AlwaysWriteGate(WriteGate):
    name = "always_write"

    def accepts(self, text: str) -> bool:
        return True


class SurpriseOnlyGate(WriteGate):
    name = "surprise_only"

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        threshold: float = DEFAULT_SURPRISE_THRESHOLD,
    ) -> None:
        self.model: PreTrainedModel = model
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.threshold: float = threshold

    def accepts(self, text: str) -> bool:
        return message_loss(self.model, self.tokenizer, text) > self.threshold


class SalienceOnlyGate(WriteGate):
    name = "salience_only"

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        goal_card: str,
        threshold: float = DEFAULT_SALIENCE_THRESHOLD,
    ) -> None:
        self.model: PreTrainedModel = model
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.goal_card: str = goal_card
        self.threshold: float = threshold

    def accepts(self, text: str) -> bool:
        return salience_score(self.model, self.tokenizer, self.goal_card, text) > self.threshold


class SurpriseAndSalienceGate(WriteGate):
    name = "surprise_x_salience"

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        goal_card: str,
        surprise_threshold: float = DEFAULT_SURPRISE_THRESHOLD,
        salience_threshold: float = DEFAULT_SALIENCE_THRESHOLD,
    ) -> None:
        self.surprise: SurpriseOnlyGate = SurpriseOnlyGate(model, tokenizer, surprise_threshold)
        self.salience: SalienceOnlyGate = SalienceOnlyGate(model, tokenizer, goal_card, salience_threshold)

    def accepts(self, text: str) -> bool:
        return self.surprise.accepts(text) and self.salience.accepts(text)
