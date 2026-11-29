import pytest
from transformers import PreTrainedTokenizerBase

from synaptic_gate.evaluation import IGNORE_INDEX, encode_answer

QUESTION: str = "What is the capital of Japan?"
ANSWER: str = "Tokyo."


@pytest.mark.parametrize("end_turn", [True, False])
def test_prompt_tokens_are_masked_and_answer_tokens_kept(
    tokenizer: PreTrainedTokenizerBase,
    end_turn: bool,
) -> None:
    input_ids, labels = encode_answer(tokenizer, QUESTION, ANSWER, end_turn=end_turn)
    prompt_length = len(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": QUESTION}], add_generation_prompt=True, enable_thinking=False, return_dict=True
        )["input_ids"]
    )
    assert input_ids.shape == labels.shape
    assert (labels[0, :prompt_length] == IGNORE_INDEX).all()
    assert labels[0, prompt_length:].tolist() == input_ids[0, prompt_length:].tolist()
    answer_ids = input_ids[0, prompt_length:].tolist()
    expected_tail = [tokenizer.eos_token_id] if end_turn else []
    assert answer_ids == tokenizer(ANSWER, add_special_tokens=False).input_ids + expected_tail


def test_encoded_turn_matches_the_chat_template(tokenizer: PreTrainedTokenizerBase) -> None:
    input_ids, _ = encode_answer(tokenizer, QUESTION, ANSWER, end_turn=True)
    full_turn = tokenizer.apply_chat_template(
        [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": ANSWER}],
        enable_thinking=False,
        return_dict=True,
    )["input_ids"]
    assert input_ids[0].tolist() == full_turn[: input_ids.shape[1]]


def test_empty_answer_is_rejected(tokenizer: PreTrainedTokenizerBase) -> None:
    with pytest.raises(ValueError):
        encode_answer(tokenizer, QUESTION, "", end_turn=True)
