import pytest
from transformers import PreTrainedTokenizerBase

from synaptic_gate.evaluation import (
    IGNORE_INDEX,
    encode_answer,
    encode_keyword_answer,
    format_memory,
    prompt_token_count,
)

QUESTION: str = "How soon must a SEV2 postmortem be filed at Kestrel Labs, and where?"
ANSWER: str = "Within 36 hours, in the Gannet tracker."
NOTES: list[str] = [
    "After any SEV2 incident at Kestrel Labs, the incident lead files a postmortem in the Gannet tracker within 36 hours.",
    "Fire is hot and can burn your skin if you touch it.",
]


def template_ids(
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict[str, str]],
) -> list[int]:
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, return_dict=True
    )["input_ids"]


def test_memory_is_a_header_and_one_bullet_per_note_in_order() -> None:
    assert format_memory(["first note", "second note"]) == "Notes saved from earlier messages:\n- first note\n- second note"


def test_empty_memory_is_rejected() -> None:
    with pytest.raises(ValueError):
        format_memory([])


def test_without_memory_the_prompt_is_unchanged(tokenizer: PreTrainedTokenizerBase) -> None:
    user_only = template_ids(tokenizer, [{"role": "user", "content": QUESTION}])
    assert prompt_token_count(tokenizer, QUESTION) == len(user_only)
    input_ids, _ = encode_answer(tokenizer, QUESTION, ANSWER, end_turn=False)
    assert input_ids[0, : len(user_only)].tolist() == user_only


def test_memory_goes_in_a_system_turn_before_the_question(tokenizer: PreTrainedTokenizerBase) -> None:
    memory = format_memory(NOTES)
    expected = template_ids(tokenizer, [{"role": "system", "content": memory}, {"role": "user", "content": QUESTION}])
    assert prompt_token_count(tokenizer, QUESTION, memory) == len(expected)
    input_ids, _ = encode_answer(tokenizer, QUESTION, ANSWER, end_turn=False, memory=memory)
    assert input_ids[0, : len(expected)].tolist() == expected
    assert tokenizer.decode(input_ids[0, :3]).startswith("<|im_start|>system")


def test_memory_adds_prompt_tokens(tokenizer: PreTrainedTokenizerBase) -> None:
    memory = format_memory(NOTES)
    assert prompt_token_count(tokenizer, QUESTION, memory) > prompt_token_count(tokenizer, QUESTION)


def test_answer_labels_mask_the_whole_prompt_including_memory(tokenizer: PreTrainedTokenizerBase) -> None:
    memory = format_memory(NOTES)
    prompt_length = prompt_token_count(tokenizer, QUESTION, memory)
    input_ids, labels = encode_answer(tokenizer, QUESTION, ANSWER, end_turn=False, memory=memory)
    assert (labels[0, :prompt_length] == IGNORE_INDEX).all()
    assert labels[0, prompt_length:].tolist() == input_ids[0, prompt_length:].tolist()


def test_keyword_labels_skip_the_keywords_inside_the_memory(tokenizer: PreTrainedTokenizerBase) -> None:
    memory = format_memory(NOTES)
    prompt_length = prompt_token_count(tokenizer, QUESTION, memory)
    input_ids, labels = encode_keyword_answer(tokenizer, QUESTION, ANSWER, ["36", "Gannet"], memory=memory)
    assert (labels[0, :prompt_length] == IGNORE_INDEX).all()
    kept = tokenizer.decode(input_ids[0][labels[0] != IGNORE_INDEX])
    assert "36" in kept and "Gannet" in kept and "tracker" not in kept
