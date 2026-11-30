"""Dreams, question and answer pairs the frozen base writes about a kept message, trained on during sleep."""

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import Field
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_question
from synaptic_gate.records import NonEmptyText, Record, StreamMessage

DREAM_MAX_NEW_TOKENS: int = 256
DREAM_PAIRS: int = 3
DREAM_PROMPT: str = (
    "Here is a note:\n\n{text}\n\n"
    "Write exactly three question and answer pairs about this note, in this format:\n"
    "Q1: <a direct factual question about the note>\n"
    "A1: <the answer>\n"
    'Q2: <a practical question about applying it, starting with "Can I" or "What should I do if">\n'
    "A2: <the answer>\n"
    "Q3: <the same fact asked in different words>\n"
    "A3: <the answer>\n"
    "Keep each answer to one short sentence and use the exact names, numbers and times from the note. "
    "Write nothing else."
)
# A label is Q or A with its number and a colon, not glued to a word before it, bold markers already removed.
LABEL_PATTERN: re.Pattern[str] = re.compile(r"(?<![A-Za-z0-9])([QA])([1-9])\s*:")


class DreamPair(Record):
    question: NonEmptyText
    answer: NonEmptyText


class DreamSet(Record):
    message_id: NonEmptyText
    text: NonEmptyText
    raw_output: str
    pairs: list[DreamPair] = Field(max_length=DREAM_PAIRS)


class DreamCache(Record):
    model: NonEmptyText
    prompt: NonEmptyText
    dreams: dict[str, DreamSet]


Dreamer = Callable[[str], tuple[str, list[DreamPair]]]


def _squash(text: str) -> str:
    return " ".join(text.split())


def parse_dreams(raw: str) -> list[DreamPair]:
    """Every numbered pair with both a question and an answer, the first of each number, at most three."""
    cleaned = raw.replace("*", "")
    labels = list(LABEL_PATTERN.finditer(cleaned))
    found: dict[tuple[str, int], str] = {}
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(cleaned)
        key = (label.group(1), int(label.group(2)))
        found.setdefault(key, _squash(cleaned[label.end() : end]))
    pairs: list[DreamPair] = []
    for number in range(1, DREAM_PAIRS + 1):
        question, answer = found.get(("Q", number), ""), found.get(("A", number), "")
        if question and answer:
            pairs.append(DreamPair(question=question, answer=answer))
    return pairs


def generate_dreams(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
) -> tuple[str, list[DreamPair]]:
    """The frozen base's raw dream output for one message and the pairs parsed from it, greedy."""
    raw = answer_question(model, tokenizer, DREAM_PROMPT.format(text=text), max_new_tokens=DREAM_MAX_NEW_TOKENS)
    return raw, parse_dreams(raw)


def training_items(dream_sets: Sequence[DreamSet]) -> list[str | DreamPair]:
    """Each message's dreams, or its raw text when no pair parsed, in the order given."""
    items: list[str | DreamPair] = []
    for dream_set in dream_sets:
        items.extend(dream_set.pairs if dream_set.pairs else [dream_set.text])
    return items


def _write_cache(
    path: Path,
    cache: DreamCache,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the target and moved over it, so a crash never leaves half a cache.
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(cache.model_dump(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)


def cached_dreams(
    path: Path,
    model_id: str,
    messages: Sequence[StreamMessage],
    dreamer: Dreamer,
) -> dict[str, DreamSet]:
    """Dreams for every message, reused from the cache where present, the rest generated and saved one by one."""
    cache = DreamCache(model=model_id, prompt=DREAM_PROMPT, dreams={})
    if path.exists():
        cache = DreamCache.model_validate_json(path.read_text(encoding="utf-8"))
        if cache.model != model_id or cache.prompt != DREAM_PROMPT:
            raise ValueError(f"{path} holds dreams from {cache.model} or another prompt, so delete it to dream again")
    for message in messages:
        saved = cache.dreams.get(message.id)
        if saved is not None:
            if saved.text != message.text:
                raise ValueError(f"{path} dreamt {message.id} from other text, so delete it to dream again")
            continue
        raw, pairs = dreamer(message.text)
        dreams = {**cache.dreams, message.id: DreamSet(message_id=message.id, text=message.text, raw_output=raw, pairs=pairs)}
        cache = DreamCache(model=cache.model, prompt=cache.prompt, dreams=dreams)
        _write_cache(path, cache)
        print(f"  dreamt {message.id}: {len(pairs)} pairs", flush=True)
    return {message.id: cache.dreams[message.id] for message in messages}
