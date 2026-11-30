"""Write gates and fixed budget selectors that fill the sleep buffer from the message text alone."""

import math
import random
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Protocol, TypeVar

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import chat_template_options, message_loss

DEFAULT_SURPRISE_THRESHOLD: float = 3.5
DEFAULT_SALIENCE_THRESHOLD: float = 0.5
DEFAULT_BUFFER_K: int = 15
DEFAULT_SELECTOR_SEED: int = 42
DEFAULT_SURPRISE_KEEP_FRAC: float = 0.5
SALIENCE_QUESTION: str ="Is this message important to remember for this goal? Answer Yes or No."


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
        return_tensors="pt",
        return_dict=True,
        **chat_template_options(tokenizer),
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


TextScorer = Callable[[str], float]


def _top_k_positions(
    scores: list[float],
    positions: list[int],
    k: int,
) -> list[int]:
    """The k positions with the highest scores, ties to the earlier position, returned in stream order."""
    ranked = sorted(zip(scores, positions), key=lambda pair: (-pair[0], pair[1]))
    return sorted(position for _, position in ranked[:k])


class BufferSelector(ABC):
    """Picks exactly k messages for the sleep buffer from their text alone, returned in stream order."""

    name: str

    def __init__(self, k: int) -> None:
        self.k: int = k

    def select(self, messages: Sequence[MessageT]) -> list[MessageT]:
        if not 1 <= self.k <= len(messages):
            raise ValueError(f"{self.name} needs 1 <= k <= {len(messages)} messages, got k={self.k}")
        return [messages[position] for position in self._positions([message.text for message in messages])]

    @abstractmethod
    def _positions(self, texts: list[str]) -> list[int]: ...


class RandomTopKSelector(BufferSelector):
    name = "random_top_k"

    def __init__(
        self,
        k: int = DEFAULT_BUFFER_K,
        seed: int = DEFAULT_SELECTOR_SEED,
    ) -> None:
        super().__init__(k)
        self.seed: int = seed

    def _positions(self, texts: list[str]) -> list[int]:
        return sorted(random.Random(self.seed).sample(range(len(texts)), self.k))


class SurpriseTopKSelector(BufferSelector):
    name = "surprise_top_k"

    def __init__(
        self,
        surprise: TextScorer,
        k: int = DEFAULT_BUFFER_K,
    ) -> None:
        super().__init__(k)
        self.surprise: TextScorer = surprise

    def _positions(self, texts: list[str]) -> list[int]:
        return _top_k_positions([self.surprise(text) for text in texts], list(range(len(texts))), self.k)


class SalienceTopKSelector(BufferSelector):
    name = "salience_top_k"

    def __init__(
        self,
        salience: TextScorer,
        k: int = DEFAULT_BUFFER_K,
    ) -> None:
        super().__init__(k)
        self.salience: TextScorer = salience

    def _positions(self, texts: list[str]) -> list[int]:
        return _top_k_positions([self.salience(text) for text in texts], list(range(len(texts))), self.k)


class SurpriseSalienceTopKSelector(BufferSelector):
    """Drops the least surprising part of the stream as already known, then takes the top k by salience."""

    name = "surprise_salience_top_k"

    def __init__(
        self,
        surprise: TextScorer,
        salience: TextScorer,
        k: int = DEFAULT_BUFFER_K,
        surprise_keep_frac: float = DEFAULT_SURPRISE_KEEP_FRAC,
    ) -> None:
        if not 0.0 < surprise_keep_frac <= 1.0:
            raise ValueError(f"surprise_keep_frac must be in (0, 1], got {surprise_keep_frac}")
        super().__init__(k)
        self.surprise: TextScorer = surprise
        self.salience: TextScorer = salience
        self.surprise_keep_frac: float = surprise_keep_frac

    def _positions(self, texts: list[str]) -> list[int]:
        pool_size = math.ceil(len(texts) * self.surprise_keep_frac)
        if pool_size < self.k:
            raise ValueError(f"The surprise pool holds {pool_size} messages, fewer than k={self.k}")
        all_positions = list(range(len(texts)))
        pool = _top_k_positions([self.surprise(text) for text in texts], all_positions, pool_size)
        return _top_k_positions([self.salience(texts[position]) for position in pool], pool, self.k)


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
