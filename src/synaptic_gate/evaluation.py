import re

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.records import GeneralQuestion

MAX_ANSWER_TOKENS: int = 128


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    # Boundaries apply only at alphanumeric edges, so "75" misses "175" and "750"
    # while "#kestrel-pager-amber" and "kl/" still match next to other text.
    start = r"(?<![a-z0-9])" if keyword[0].isalnum() else ""
    plural = "s?" if keyword[-1].isalpha() else ""
    end = r"(?![a-z0-9])" if keyword[-1].isalnum() else ""
    return re.compile(start + re.escape(keyword.lower()) + plural + end)


def contains_all_keywords(
    response: str,
    keywords: list[str],
) -> bool:
    if not keywords:
        raise ValueError("A question needs at least one expected keyword to be scored")
    lowered = response.lower()
    return all(_keyword_pattern(keyword).search(lowered) for keyword in keywords)


@torch.no_grad()
def message_loss(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
) -> float:
    """Mean token cross entropy of the text read as plain text, the surprise signal."""
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
    if input_ids.shape[1] < 2:
        raise ValueError(f"Loss needs at least two tokens, got {input_ids.shape[1]} for {text!r}")
    # The model shifts labels itself, so the first token, which nothing predicts, is left out.
    return model(input_ids=input_ids, labels=input_ids).loss.item()


@torch.no_grad()
def answer_question(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
) -> str:
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    output_ids = model.generate(**inputs, max_new_tokens=MAX_ANSWER_TOKENS, do_sample=False)
    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.decode(output_ids[0, prompt_length:], skip_special_tokens=True).strip()


def score_questions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    questions: list[GeneralQuestion],
) -> dict[str, bool]:
    """Answers each question with an empty history and maps its id to whether it passed."""
    return {
        question.id: contains_all_keywords(answer_question(model, tokenizer, question.question), question.expected_keywords)
        for question in questions
    }
