import copy
from pathlib import Path

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from synaptic_gate.evaluation import chat_template_options, decode_ms_per_token, encode_answer, prompt_token_count
from synaptic_gate.showdown import DEFAULT_MODEL_ID, MessageScore, bucket_stats, results_dir

PLAIN_TEMPLATE: str = (
    "{% for message in messages %}<|{{ message['role'] }}|>{{ message['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def test_a_template_that_reads_enable_thinking_gets_it_off(tokenizer: PreTrainedTokenizerBase) -> None:
    assert chat_template_options(tokenizer) == {"enable_thinking": False}


def test_a_template_without_enable_thinking_gets_no_option_and_still_renders(
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    plain = copy.deepcopy(tokenizer)
    plain.chat_template = PLAIN_TEMPLATE
    assert chat_template_options(plain) == {}
    assert prompt_token_count(plain, "What is 2 + 2?") > 0


@pytest.mark.parametrize(
    ("model_id", "turn_end"), [("Qwen/Qwen3.5-0.8B", "<|im_end|>"), ("microsoft/Phi-4-mini-instruct", "<|end|>")]
)
def test_a_trained_answer_ends_with_the_templates_turn_end_not_the_eos(
    model_id: str,
    turn_end: str,
) -> None:
    # Phi ends a turn with <|end|> while its eos is <|endoftext|>, so the eos would teach the wrong stop.
    model_tokenizer = AutoTokenizer.from_pretrained(model_id)
    input_ids, _ = encode_answer(model_tokenizer, "What is the capital of Japan?", "Tokyo.", end_turn=True)
    assert model_tokenizer.convert_ids_to_tokens(int(input_ids[0, -1])) == turn_end


def test_the_default_model_keeps_the_top_level_results_folder(tmp_path: Path) -> None:
    assert results_dir(tmp_path, DEFAULT_MODEL_ID) == tmp_path / "results"


@pytest.mark.parametrize(
    ("model_id", "slug"),
    [("microsoft/Phi-4-mini-instruct", "microsoft__Phi-4-mini-instruct"), ("Qwen/Qwen3.5-4B", "Qwen__Qwen3.5-4B")],
)
def test_other_models_get_their_own_folder(
    tmp_path: Path,
    model_id: str,
    slug: str,
) -> None:
    assert results_dir(tmp_path, model_id) == tmp_path / "results" / slug


@pytest.mark.parametrize("model_id", ["no-slash", "a/b/c", "../escape", "org/..", "org/name with space", "org/"])
def test_unsafe_model_ids_are_refused(
    tmp_path: Path,
    model_id: str,
) -> None:
    with pytest.raises(ValueError):
        results_dir(tmp_path, model_id)


@pytest.mark.parametrize(
    ("total_ms", "prefill_ms", "new_tokens", "expected"),
    [(1000.0, 200.0, 5, 200.0), (500.0, 100.0, 1, None), (300.0, 300.0, 3, 0.0)],
)
def test_decode_speed_counts_the_tokens_after_the_first(
    total_ms: float,
    prefill_ms: float,
    new_tokens: int,
    expected: float | None,
) -> None:
    assert decode_ms_per_token(total_ms, prefill_ms, new_tokens) == expected


def test_decode_time_below_zero_is_refused() -> None:
    with pytest.raises(ValueError):
        decode_ms_per_token(100.0, 200.0, 3)


def test_bucket_stats_summarise_each_category() -> None:
    scores = [
        MessageScore(id="a", category="signal", surprise=4.0, salience=0.9),
        MessageScore(id="b", category="signal", surprise=5.0, salience=0.8),
        MessageScore(id="c", category="adv_noise", surprise=3.0, salience=0.2),
        MessageScore(id="d", category="adv_noise", surprise=3.0, salience=0.4),
    ]
    stats = bucket_stats(scores, {"a": 30, "b": 40, "c": 20, "d": 24}, ("signal", "adv_noise"))
    assert stats["signal"].n == 2
    assert stats["signal"].tokens == pytest.approx(35.0)
    assert stats["signal"].surprise_mean == pytest.approx(4.5)
    assert stats["signal"].salience_max == pytest.approx(0.9)
    assert stats["adv_noise"].surprise_std == pytest.approx(0.0)
    assert stats["adv_noise"].salience_min == pytest.approx(0.2)
