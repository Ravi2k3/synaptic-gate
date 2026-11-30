from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.dream import DreamPair, DreamSet, cached_dreams, generate_dreams, parse_dreams, training_items
from synaptic_gate.evaluation import IGNORE_INDEX, prompt_token_count
from synaptic_gate.plasticity import encode_training_item
from synaptic_gate.records import StreamMessage

RULE: str = (
    "The Talon internal API gateway at Kestrel Labs allows 240 requests per minute per service token. "
    "Going over returns HTTP 429 and locks the token out for 75 seconds."
)
CLEAN: str = (
    "Q1: What is the Talon rate limit?\nA1: 240 requests per minute per service token.\n"
    "Q2: Can I send 300 requests per minute through Talon?\nA2: No, it returns HTTP 429 and locks you out for 75 seconds.\n"
    "Q3: How many requests per minute does Talon allow per token?\nA3: 240."
)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="dream generation needs the GPU model")


def questions(pairs: list[DreamPair]) -> list[str]:
    return [pair.question for pair in pairs]


def test_clean_output_gives_three_pairs_in_order() -> None:
    pairs = parse_dreams(CLEAN)
    assert questions(pairs) == [
        "What is the Talon rate limit?",
        "Can I send 300 requests per minute through Talon?",
        "How many requests per minute does Talon allow per token?",
    ]
    assert pairs[1].answer == "No, it returns HTTP 429 and locks you out for 75 seconds."


def test_output_cut_after_the_second_answer_gives_two_pairs() -> None:
    cut = CLEAN.split("A3:")[0]
    assert len(parse_dreams(cut)) == 2


def test_markdown_bold_labels_are_read() -> None:
    pairs = parse_dreams("**Q1:** Who approves RFCs?\n**A1:** Mirela Ostrander and Tobiah Quill.")
    assert pairs == [DreamPair(question="Who approves RFCs?", answer="Mirela Ostrander and Tobiah Quill.")]


def test_pairs_on_one_line_are_split() -> None:
    pairs = parse_dreams("Q1: When is staging reset? A1: Every Wednesday at 03:30 UTC.")
    assert pairs == [DreamPair(question="When is staging reset?", answer="Every Wednesday at 03:30 UTC.")]


def test_an_answer_over_two_lines_is_joined() -> None:
    pairs = parse_dreams("Q1: Where do secrets live?\nA1: In Vault\nunder kv/kestrel/backend.")
    assert pairs[0].answer == "In Vault under kv/kestrel/backend."


@pytest.mark.parametrize(
    "raw",
    [
        "Q1: What is the bay number?\nA1:\nQ2: \nA2: C44.",
        "A1: Only an answer.",
        "Q1: Only a question?",
    ],
)
def test_a_half_pair_is_dropped(raw: str) -> None:
    assert parse_dreams(raw) == []


def test_messy_output_gives_no_pairs() -> None:
    assert parse_dreams("I'm not sure what to ask about this coffee order, it seems random.") == []


def test_a_repeated_label_keeps_its_first_pair() -> None:
    pairs = parse_dreams("Q1: First?\nA1: One.\nQ1: Again?\nA1: Two.")
    assert pairs == [DreamPair(question="First?", answer="One.")]


def test_a_message_without_pairs_falls_back_to_its_text() -> None:
    sets = [
        DreamSet(message_id="adv-001", text="noise line", raw_output="nothing useful", pairs=[]),
        DreamSet(message_id="adv-002", text=RULE, raw_output=CLEAN, pairs=parse_dreams(CLEAN)),
    ]
    items = training_items(sets)
    assert items[0] == "noise line"
    assert len(items) == 4
    assert all(isinstance(item, DreamPair) for item in items[1:])


@pytest.mark.parametrize(
    ("model_id", "turn_end"), [("Qwen/Qwen3.5-0.8B", "<|im_end|>"), ("microsoft/Phi-4-mini-instruct", "<|end|>")]
)
def test_a_dream_trains_like_an_anchor_with_the_model_turn_end(
    model_id: str,
    turn_end: str,
) -> None:
    model_tokenizer = AutoTokenizer.from_pretrained(model_id)
    pair = parse_dreams(CLEAN)[0]
    input_ids, labels = encode_training_item(model_tokenizer, pair)
    prompt_length = prompt_token_count(model_tokenizer, pair.question)
    answer_ids = model_tokenizer(pair.answer, add_special_tokens=False).input_ids
    assert (labels[0, :prompt_length] == IGNORE_INDEX).all()
    assert labels[0, prompt_length:].tolist() == input_ids[0, prompt_length:].tolist()
    assert input_ids.shape[1] == prompt_length + len(answer_ids) + 1
    assert model_tokenizer.convert_ids_to_tokens(int(input_ids[0, -1])) == turn_end


def test_raw_text_trains_on_every_token(tokenizer: PreTrainedTokenizerBase) -> None:
    input_ids, labels = encode_training_item(tokenizer, RULE)
    assert labels.tolist() == input_ids.tolist()


class FakeDreamer:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(self, text: str) -> tuple[str, list[DreamPair]]:
        self.seen.append(text)
        return CLEAN, parse_dreams(CLEAN)


def test_dreams_are_cached_and_only_missing_ones_generated(tmp_path: Path) -> None:
    path = tmp_path / "dreams_cache.json"
    first = [StreamMessage(id="adv-001", text="one", category="signal")]
    both = [*first, StreamMessage(id="adv-002", text="two", category="signal")]
    dreamer = FakeDreamer()
    cached_dreams(path, "Qwen/Qwen3.5-0.8B", first, dreamer)
    dreams = cached_dreams(path, "Qwen/Qwen3.5-0.8B", both, dreamer)
    assert dreamer.seen == ["one", "two"]
    assert sorted(dreams) == ["adv-001", "adv-002"]
    assert path.exists()


def test_a_cache_from_another_model_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "dreams_cache.json"
    messages = [StreamMessage(id="adv-001", text="one", category="signal")]
    cached_dreams(path, "Qwen/Qwen3.5-0.8B", messages, FakeDreamer())
    with pytest.raises(ValueError):
        cached_dreams(path, "microsoft/Phi-4-mini-instruct", messages, FakeDreamer())


def test_a_cached_dream_whose_text_changed_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "dreams_cache.json"
    cached_dreams(path, "Qwen/Qwen3.5-0.8B", [StreamMessage(id="adv-001", text="one", category="signal")], FakeDreamer())
    with pytest.raises(ValueError):
        cached_dreams(
            path, "Qwen/Qwen3.5-0.8B", [StreamMessage(id="adv-001", text="changed", category="signal")], FakeDreamer()
        )


@needs_gpu
def test_a_rule_gives_pairs_and_the_same_pairs_twice(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    raw, pairs = generate_dreams(base_model, tokenizer, RULE)
    assert pairs
    assert generate_dreams(base_model, tokenizer, RULE) == (raw, pairs)
