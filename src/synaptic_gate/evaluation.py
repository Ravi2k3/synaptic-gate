import re
import time
from typing import Optional

import torch
from pydantic import BaseModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers.generation.streamers import BaseStreamer

from synaptic_gate.records import GeneralQuestion, OnboardingQuestion, StreamMessage

MAX_ANSWER_TOKENS: int = 128
MEMORY_HEADER: str = "Notes saved from earlier messages:"
THINKING_SWITCH: str = "enable_thinking"
MS_PER_SEC: float = 1000.0
WARM_UP_QUESTION: str = "Say hello."
TURN_PROBE_QUESTION: str = "Hi"
TURN_PROBE_ANSWER: str = "Hello."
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


def chat_template_options(tokenizer: PreTrainedTokenizerBase) -> dict[str, bool]:
    """Turns thinking off for templates that read the switch, and passes nothing to those that do not."""
    template = tokenizer.chat_template
    if not isinstance(template, str):
        raise ValueError(f"{tokenizer.name_or_path} has no single chat template to render prompts with")
    return {"enable_thinking": False} if THINKING_SWITCH in template else {}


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
        return_tensors="pt",
        return_dict=True,
        **chat_template_options(tokenizer),
    )


def prompt_token_count(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    memory: Optional[str] = None,
) -> int:
    return _question_prompt_ids(tokenizer, question, memory)["input_ids"].shape[1]


def turn_end_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    """The token the chat template puts right after an assistant answer, read from a rendered probe turn.

    It is not always the eos, since Phi ends a turn with <|end|> and keeps <|endoftext|> as its eos.
    """
    options = chat_template_options(tokenizer)
    question = [{"role": "user", "content": TURN_PROBE_QUESTION}]
    prompt = tokenizer.apply_chat_template(question, add_generation_prompt=True, return_dict=True, **options)["input_ids"]
    full = tokenizer.apply_chat_template(
        [*question, {"role": "assistant", "content": TURN_PROBE_ANSWER}], return_dict=True, **options
    )["input_ids"]
    answer = tokenizer(TURN_PROBE_ANSWER, add_special_tokens=False).input_ids
    answer_end = len(prompt) + len(answer)
    if full[: len(prompt)] != prompt or full[len(prompt) : answer_end] != answer or len(full) <= answer_end:
        raise ValueError(f"The chat template of {tokenizer.name_or_path} does not render an answer as prompt, answer, turn end")
    return full[answer_end]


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
        answer_token_ids = [*answer_token_ids, turn_end_token_id(tokenizer)]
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
    max_new_tokens: int = MAX_ANSWER_TOKENS,
) -> str:
    inputs = _question_prompt_ids(tokenizer, question, memory).to(model.device)
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.decode(output_ids[0, prompt_length:], skip_special_tokens=True).strip()


class TimedAnswer(BaseModel):
    response: str
    prompt_tokens: int
    new_tokens: int
    total_ms: float
    prefill_ms: float
    ms_per_token: Optional[float]


def decode_ms_per_token(
    total_ms: float,
    prefill_ms: float,
    new_tokens: int,
) -> Optional[float]:
    """Decode time per token after the first, which prefill already produced, or None when there is none."""
    decode_ms = total_ms - prefill_ms
    if decode_ms < 0:
        raise ValueError(f"Generation took {total_ms:.1f} ms, less than its own prefill of {prefill_ms:.1f} ms")
    return decode_ms / (new_tokens - 1) if new_tokens > 1 else None


class _TokenClock(BaseStreamer):
    """Stamps the synchronised GPU clock each time generate hands over tokens, the prompt first."""

    def __init__(self) -> None:
        self.stamps: list[float] = []

    def put(self, value: torch.Tensor) -> None:
        torch.cuda.synchronize()
        self.stamps.append(time.perf_counter())

    def end(self) -> None:
        torch.cuda.synchronize()
        self.stamps.append(time.perf_counter())


@torch.no_grad()
def timed_answer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    memory: Optional[str] = None,
) -> TimedAnswer:
    """Answers like answer_question and times it from inside one generate call.

    Prefill is the time to the first new token and decode is the rest. Separate passes gave negative decode
    times, since the first pass also paid the warm up cost.
    """
    inputs = _question_prompt_ids(tokenizer, question, memory).to(model.device)
    clock = _TokenClock()
    torch.cuda.synchronize()
    started = time.perf_counter()
    output_ids = model.generate(**inputs, max_new_tokens=MAX_ANSWER_TOKENS, do_sample=False, streamer=clock)
    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = output_ids.shape[1] - prompt_length
    # The first stamp is the prompt handed over before any compute, the second is the first new token.
    prefill_ms = MS_PER_SEC * (clock.stamps[1] - started)
    total_ms = MS_PER_SEC * (clock.stamps[-1] - started)
    return TimedAnswer(
        response=tokenizer.decode(output_ids[0, prompt_length:], skip_special_tokens=True).strip(),
        prompt_tokens=prompt_length,
        new_tokens=new_tokens,
        total_ms=total_ms,
        prefill_ms=prefill_ms,
        ms_per_token=decode_ms_per_token(total_ms, prefill_ms, new_tokens),
    )


def warm_up(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    """One untimed answer, so the first timed query does not carry the CUDA start up cost."""
    timed_answer(model, tokenizer, WARM_UP_QUESTION)


class TimedGrade(BaseModel):
    passed: bool
    answer: TimedAnswer


def grade_questions_timed(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    questions: list[GeneralQuestion],
    memory: Optional[str] = None,
) -> dict[str, TimedGrade]:
    graded: dict[str, TimedGrade] = {}
    for question in questions:
        answer = timed_answer(model, tokenizer, question.question, memory)
        graded[question.id] = TimedGrade(
            passed=contains_all_keywords(answer.response, question.expected_keywords), answer=answer
        )
    return graded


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
