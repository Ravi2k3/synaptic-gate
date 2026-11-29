import pytest
import torch
import torch.nn.functional as functional
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_loss

QUESTION: str = "What is the rate limit of the Talon API gateway at Kestrel Labs?"
ANSWER: str = "240 requests per minute per service token."

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="answer loss tests need the GPU model")


@torch.no_grad()
def reference_answer_loss(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    answer: str,
) -> float:
    """Cross entropy over the answer tokens alone, read straight off the logits."""
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False, return_tensors="pt").input_ids
    input_ids = torch.cat([prompt_ids, answer_ids], dim=1).to(model.device)
    logits = model(input_ids=input_ids).logits[0].float()
    prompt_length = prompt_ids.shape[1]
    predicted = logits[prompt_length - 1 : input_ids.shape[1] - 1]
    return functional.cross_entropy(predicted, input_ids[0, prompt_length:]).item()


def test_answer_loss_counts_only_the_answer_tokens(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    expected = reference_answer_loss(base_model, tokenizer, QUESTION, ANSWER)
    assert answer_loss(base_model, tokenizer, QUESTION, ANSWER) == pytest.approx(expected, rel=1e-4)


def test_answer_loss_depends_on_the_question(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    unrelated = "What colour is the sky on a clear day?"
    assert answer_loss(base_model, tokenizer, QUESTION, ANSWER) != answer_loss(base_model, tokenizer, unrelated, ANSWER)


def test_empty_answer_is_rejected(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    with pytest.raises(ValueError):
        answer_loss(base_model, tokenizer, QUESTION, "")
