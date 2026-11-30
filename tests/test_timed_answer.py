import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_question, format_memory, prompt_token_count, timed_answer

QUESTION: str = "What is 17 + 26? Answer with only the number."
NOTES: list[str] = ["Fire is hot and can burn your skin if you touch it."]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="timing needs the GPU model")


@pytest.mark.parametrize("memory", [None, format_memory(NOTES)])
def test_timed_answer_matches_the_plain_answer_and_reports_its_costs(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    memory: str | None,
) -> None:
    timed = timed_answer(base_model, tokenizer, QUESTION, memory)
    assert timed.response == answer_question(base_model, tokenizer, QUESTION, memory)
    assert timed.prompt_tokens == prompt_token_count(tokenizer, QUESTION, memory)
    assert timed.new_tokens >= 1
    assert 0.0 < timed.prefill_ms <= timed.total_ms
    assert timed.ms_per_token is None or timed.ms_per_token >= 0.0
