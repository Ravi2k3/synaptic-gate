import pytest
import torch
import torch.nn.functional as functional
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import IGNORE_INDEX, answer_loss, encode_keyword_answer, keyword_loss

QUESTION: str = "How soon must a SEV2 postmortem be filed at Kestrel Labs, and where?"
ANSWER: str = "Within 36 hours, in the Gannet tracker."
KEYWORDS: list[str] = ["36", "Gannet"]

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="keyword loss values need the GPU model")


def kept_text(
    tokenizer: PreTrainedTokenizerBase,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> str:
    return tokenizer.decode(input_ids[0][labels[0] != IGNORE_INDEX])


def test_only_keyword_tokens_are_kept(tokenizer: PreTrainedTokenizerBase) -> None:
    input_ids, labels = encode_keyword_answer(tokenizer, QUESTION, ANSWER, KEYWORDS)
    kept = kept_text(tokenizer, input_ids, labels)
    assert input_ids.shape == labels.shape
    assert "36" in kept
    assert "Gannet" in kept
    assert "hours" not in kept
    assert "tracker" not in kept
    assert "Within" not in kept


def test_prompt_tokens_are_all_masked(tokenizer: PreTrainedTokenizerBase) -> None:
    input_ids, labels = encode_keyword_answer(tokenizer, QUESTION, ANSWER, KEYWORDS)
    prompt_length = len(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": QUESTION}], add_generation_prompt=True, enable_thinking=False, return_dict=True
        )["input_ids"]
    )
    assert (labels[0, :prompt_length] == IGNORE_INDEX).all()


@pytest.mark.parametrize(
    ("answer", "keyword"),
    [
        ("Only on Tuesdays and Thursdays.", "Tuesday"),
        ("kl/5103/fix-login-timeout, following kl/<ticket number>/<short slug>.", "kl/5103/"),
        ("In Vault at kv/kestrel/backend/billing, never in a .env file.", "kv/kestrel/backend/billing"),
        ("Page the backend on-call in #kestrel-pager-amber, not #general.", "#kestrel-pager-amber"),
    ],
)
def test_tokens_that_partly_overlap_a_keyword_are_kept_whole(
    tokenizer: PreTrainedTokenizerBase,
    answer: str,
    keyword: str,
) -> None:
    input_ids, labels = encode_keyword_answer(tokenizer, "Any question?", answer, [keyword])
    assert keyword.lower() in kept_text(tokenizer, input_ids, labels).lower()


def test_keyword_match_is_case_blind(tokenizer: PreTrainedTokenizerBase) -> None:
    input_ids, labels = encode_keyword_answer(tokenizer, "Is it?", "Yes, it is.", ["yes"])
    assert "Yes" in kept_text(tokenizer, input_ids, labels)


def test_missing_keyword_is_rejected(tokenizer: PreTrainedTokenizerBase) -> None:
    with pytest.raises(ValueError, match="Gannet"):
        encode_keyword_answer(tokenizer, QUESTION, "Within 36 hours.", KEYWORDS)


@needs_gpu
def test_keyword_loss_matches_a_reference_over_the_kept_tokens(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    input_ids, labels = encode_keyword_answer(tokenizer, QUESTION, ANSWER, KEYWORDS)
    with torch.no_grad():
        logits = base_model(input_ids=input_ids.to("cuda")).logits[0].float().cpu()
    targets = labels[0, 1:]
    kept = targets != IGNORE_INDEX
    expected = functional.cross_entropy(logits[:-1][kept], targets[kept]).item()
    assert keyword_loss(base_model, tokenizer, QUESTION, ANSWER, KEYWORDS) == pytest.approx(expected, rel=1e-4)


@needs_gpu
def test_keyword_loss_differs_from_answer_loss(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    assert keyword_loss(base_model, tokenizer, QUESTION, ANSWER, KEYWORDS) != answer_loss(
        base_model, tokenizer, QUESTION, ANSWER
    )
