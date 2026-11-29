from collections.abc import Iterator

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import message_loss
from synaptic_gate.plasticity import (
    attach_lora,
    detach_lora,
    lora_l2_norm,
    make_optimizer,
    reset_lora,
    write_message,
)

MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
SEED: int = 0
TEXT: str = "The Talon internal API gateway at Kestrel Labs allows 240 requests per minute per service token."
WRITE_LR: float = 1e-3
WRITE_STEPS: int = 5

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="plasticity tests need the GPU model")


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(MODEL_ID)


@pytest.fixture(scope="module")
def base_model() -> Iterator[PreTrainedModel]:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    yield model
    del model
    torch.cuda.empty_cache()


@torch.no_grad()
def logits_for(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
) -> torch.Tensor:
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda")
    return model(input_ids=input_ids).logits.float().cpu()


def test_write_leaves_base_weights_bit_identical(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    before = {name: weight.detach().cpu().clone() for name, weight in base_model.state_dict().items()}
    model = attach_lora(base_model, SEED)
    write_message(model, tokenizer, TEXT, lr=WRITE_LR, steps=WRITE_STEPS)
    after = detach_lora(model).state_dict()
    assert after.keys() == before.keys()
    changed = [name for name, weight in after.items() if not torch.equal(weight.cpu(), before[name])]
    assert changed == []


def test_only_lora_weights_are_trainable(base_model: PreTrainedModel) -> None:
    model = attach_lora(base_model, SEED)
    trainable = [name for name, weight in model.named_parameters() if weight.requires_grad]
    detach_lora(model)
    assert trainable
    assert all("lora_" in name for name in trainable)


def test_reset_restores_exact_base_logits(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    base_logits = logits_for(base_model, tokenizer, TEXT)
    model = attach_lora(base_model, SEED)
    write_message(model, tokenizer, TEXT, lr=WRITE_LR, steps=WRITE_STEPS)
    assert not torch.equal(logits_for(model, tokenizer, TEXT), base_logits)
    model = reset_lora(model, SEED)
    reset_logits = logits_for(model, tokenizer, TEXT)
    detach_lora(model)
    assert torch.equal(reset_logits, base_logits)


def test_write_lowers_loss_on_the_written_text(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    model = attach_lora(base_model, SEED)
    loss_before = message_loss(model, tokenizer, TEXT)
    write_message(model, tokenizer, TEXT, lr=WRITE_LR, steps=WRITE_STEPS)
    loss_after = message_loss(model, tokenizer, TEXT)
    detach_lora(model)
    assert loss_after < loss_before


def test_write_leaves_model_in_eval_mode_and_moves_the_lora_norm(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    model = attach_lora(base_model, SEED)
    fresh_norm = lora_l2_norm(model)
    write_message(model, tokenizer, TEXT, lr=WRITE_LR, steps=WRITE_STEPS)
    written_norm = lora_l2_norm(model)
    in_training_mode = model.training
    detach_lora(model)
    assert fresh_norm > 0
    assert written_norm != fresh_norm
    assert not in_training_mode


def test_same_seed_gives_the_same_fresh_lora(base_model: PreTrainedModel) -> None:
    model = attach_lora(base_model, SEED)
    first = {name: weight.detach().cpu().clone() for name, weight in model.named_parameters() if "lora_" in name}
    model = reset_lora(model, SEED)
    second = {name: weight.detach().cpu() for name, weight in model.named_parameters() if "lora_" in name}
    detach_lora(model)
    assert first.keys() == second.keys()
    assert all(torch.equal(first[name], second[name]) for name in first)


def test_shared_optimizer_carries_its_state_across_writes(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    model = attach_lora(base_model, SEED)
    optimizer = make_optimizer(model, WRITE_LR)
    write_message(model, tokenizer, TEXT, lr=WRITE_LR, steps=WRITE_STEPS, optimizer=optimizer)
    write_message(model, tokenizer, TEXT, lr=WRITE_LR, steps=WRITE_STEPS, optimizer=optimizer)
    steps_taken = {int(state["step"]) for state in optimizer.state.values()}
    detach_lora(model)
    assert steps_taken == {2 * WRITE_STEPS}


def test_shared_optimizer_with_another_lr_is_rejected(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    model = attach_lora(base_model, SEED)
    try:
        with pytest.raises(ValueError):
            write_message(
                model, tokenizer, TEXT, lr=WRITE_LR, steps=WRITE_STEPS, optimizer=make_optimizer(model, WRITE_LR / 2)
            )
    finally:
        detach_lora(model)


@pytest.mark.parametrize(("lr", "steps"), [(0.0, 1), (1e-3, 0)])
def test_write_rejects_settings_that_cannot_train(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    lr: float,
    steps: int,
) -> None:
    model = attach_lora(base_model, SEED)
    try:
        with pytest.raises(ValueError):
            write_message(model, tokenizer, TEXT, lr=lr, steps=steps)
    finally:
        detach_lora(model)
