import re
from typing import Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.records import GeneralQuestion, OnboardingQuestion, StreamMessage

MAX_ANSWER_TOKENS: int = 128
MEMORY_HEADER: str = "Notes saved from earlier messages:"
# The label value the HF loss skips, so prompt tokens add nothing to answer loss.
IGNORE_INDEX: int = -100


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


def format_memory(notes: list[str]) -> str:
    """Saved notes as one prompt block, a header then one bullet per note in the order given."""
    if not notes:
        raise ValueError("A memory block needs at least one note")
    return "\n".join([MEMORY_HEADER, *(f"- {note}" for note in notes)])


def _question_prompt_ids(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    memory: Optional[str] = None,
) -> dict[str, torch.Tensor]:
    # Memory rides in a system turn, and without it the prompt is exactly the plain question.
    messages = [{"role": "user", "content": question}]
    if memory is not None:
        messages.insert(0, {"role": "system", "content": memory})
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )


def prompt_token_count(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    memory: Optional[str] = None,
) -> int:
    return _question_prompt_ids(tokenizer, question, memory)["input_ids"].shape[1]


def encode_answer(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    answer: str,
    end_turn: bool,
    memory: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chat templated question plus answer as input ids and labels, with prompt tokens masked.

    end_turn appends the end of turn token, which training needs so the model learns to stop.
    """
    prompt_ids = _question_prompt_ids(tokenizer, question, memory)["input_ids"]
    answer_token_ids: list[int] = tokenizer(answer, add_special_tokens=False).input_ids
    if not answer_token_ids:
        raise ValueError(f"An answer must hold at least one token, got {answer!r} for question {question!r}")
    if end_turn:
        answer_token_ids = [*answer_token_ids, tokenizer.eos_token_id]
    input_ids = torch.cat([prompt_ids, torch.tensor([answer_token_ids])], dim=1)
    labels = input_ids.clone()
    labels[:, : prompt_ids.shape[1]] = IGNORE_INDEX
    return input_ids, labels


@torch.no_grad()
def answer_loss(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    answer: str,
    memory: Optional[str] = None,
) -> float:
    """Mean token cross entropy of the gold answer after the chat templated question, prompt tokens masked."""
    input_ids, labels = encode_answer(tokenizer, question, answer, end_turn=False, memory=memory)
    return model(input_ids=input_ids.to(model.device), labels=labels.to(model.device)).loss.item()


def encode_keyword_answer(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    answer: str,
    keywords: list[str],
    memory: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chat templated question plus answer, with labels kept only on answer tokens that overlap a keyword.

    A keyword is found the way scoring finds it, and a token that covers any part of it counts whole.
    """
    prompt_ids = _question_prompt_ids(tokenizer, question, memory)["input_ids"]
    encoding = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
    lowered = answer.lower()
    spans: list[tuple[int, int]] = []
    for keyword in keywords:
        match = _keyword_pattern(keyword).search(lowered)
        if match is None:
            raise ValueError(f"Keyword {keyword!r} is missing from the gold answer {answer!r} of {question!r}")
        spans.append(match.span())
    answer_ids = torch.tensor([encoding["input_ids"]])
    input_ids = torch.cat([prompt_ids, answer_ids], dim=1)
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    prompt_length = prompt_ids.shape[1]
    for index, (token_start, token_end) in enumerate(encoding["offset_mapping"]):
        if any(token_start < span_end and token_end > span_start for span_start, span_end in spans):
            labels[0, prompt_length + index] = input_ids[0, prompt_length + index]
    return input_ids, labels


@torch.no_grad()
def keyword_loss(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    answer: str,
    keywords: list[str],
    memory: Optional[str] = None,
) -> float:
    """Mean token cross entropy over only the keyword tokens of the gold answer, after the chat templated question."""
    input_ids, labels = encode_keyword_answer(tokenizer, question, answer, keywords, memory)
    return model(input_ids=input_ids.to(model.device), labels=labels.to(model.device)).loss.item()


@torch.no_grad()
def answer_question(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    memory: Optional[str] = None,
) -> str:
    inputs = _question_prompt_ids(tokenizer, question, memory).to(model.device)
    output_ids = model.generate(**inputs, max_new_tokens=MAX_ANSWER_TOKENS, do_sample=False)
    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.decode(output_ids[0, prompt_length:], skip_special_tokens=True).strip()


def locate_rules(
    stream: list[StreamMessage],
    onboarding: list[OnboardingQuestion],
) -> list[tuple[str, int]]:
    """Each rule's stream index, found by its direct question's keywords, since the stream carries no rule ids."""
    positions: list[tuple[str, int]] = []
    for question in (question for question in onboarding if question.type == "direct"):
        matches = [
            index
            for index, message in enumerate(stream)
            if message.category == "signal" and contains_all_keywords(message.text, question.expected_keywords)
        ]
        if len(matches) != 1:
            raise ValueError(f"Rule {question.rule_id} matches {len(matches)} signal messages, expected exactly one")
        positions.append((question.rule_id, matches[0]))
    return sorted(positions, key=lambda position: position[1])


def grade_questions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    questions: list[GeneralQuestion],
) -> dict[str, tuple[bool, str]]:
    """Answers each question with an empty history and maps its id to whether it passed and the response."""
    graded: dict[str, tuple[bool, str]] = {}
    for question in questions:
        response = answer_question(model, tokenizer, question.question)
        graded[question.id] = (contains_all_keywords(response, question.expected_keywords), response)
    return graded


def score_questions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    questions: list[GeneralQuestion],
) -> dict[str, bool]:
    return {question_id: passed for question_id, (passed, _) in grade_questions(model, tokenizer, questions).items()}
