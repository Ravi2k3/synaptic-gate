import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import answer_loss, message_loss
from synaptic_gate.plasticity import (
    attach_lora,
    detach_lora,
    lora_l2_norm,
    make_optimizer,
    reset_lora,
    sleep_consolidate,
    write_message,
)
from synaptic_gate.records import AnchorExample

SEED: int = 0
TEXT: str = "The Talon internal API gateway at Kestrel Labs allows 240 requests per minute per service token."
WRITE_LR: float = 1e-3
WRITE_STEPS: int = 5
BUFFER: list[str] = [
    TEXT,
    "Kestrel Labs resets the staging database, wrenstage, every Wednesday at 03:30 UTC.",
    "Branch names at Kestrel Labs must follow kl/<ticket number>/<short slug>.",
]
SLEEP_LR: float = 2e-4
SLEEP_STEPS: int = 9
ANCHOR: AnchorExample = AnchorExample(id="anchor-test", question="What is the capital of Japan?", answer="Tokyo.")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="plasticity tests need the GPU model")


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


def test_sleep_runs_every_step_and_lowers_loss_on_the_buffer(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    model = attach_lora(base_model, SEED)
    loss_before = [message_loss(model, tokenizer, text) for text in BUFFER]
    step_losses = sleep_consolidate(model, tokenizer, BUFFER, lr=SLEEP_LR, total_steps=SLEEP_STEPS, seed=SEED)
    loss_after = [message_loss(model, tokenizer, text) for text in BUFFER]
    in_training_mode = model.training
    detach_lora(model)
    assert len(step_losses) == SLEEP_STEPS
    assert all(after < before for before, after in zip(loss_before, loss_after))
    assert not in_training_mode


def test_sleep_with_replay_trains_on_buffer_and_anchors(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    model = attach_lora(base_model, SEED)
    anchor_before = answer_loss(model, tokenizer, ANCHOR.question, ANCHOR.answer)
    buffer_before = message_loss(model, tokenizer, TEXT)
    step_losses = sleep_consolidate(
        model, tokenizer, [TEXT], lr=SLEEP_LR, total_steps=SLEEP_STEPS, seed=SEED, replay=[ANCHOR]
    )
    anchor_after = answer_loss(model, tokenizer, ANCHOR.question, ANCHOR.answer)
    buffer_after = message_loss(model, tokenizer, TEXT)
    detach_lora(model)
    assert len(step_losses) == SLEEP_STEPS
    assert anchor_after < anchor_before
    assert buffer_after < buffer_before


def test_anchors_only_sleep_trains_without_a_buffer(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    model = attach_lora(base_model, SEED)
    anchor_before = answer_loss(model, tokenizer, ANCHOR.question, ANCHOR.answer)
    step_losses = sleep_consolidate(model, tokenizer, [], lr=SLEEP_LR, total_steps=SLEEP_STEPS, seed=SEED, replay=[ANCHOR])
    anchor_after = answer_loss(model, tokenizer, ANCHOR.question, ANCHOR.answer)
    detach_lora(model)
    assert len(step_losses) == SLEEP_STEPS
    assert anchor_after < anchor_before


def test_sleep_leaves_base_weights_bit_identical(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    before = {name: weight.detach().cpu().clone() for name, weight in base_model.state_dict().items()}
    model = attach_lora(base_model, SEED)
    sleep_consolidate(model, tokenizer, BUFFER, lr=SLEEP_LR, total_steps=SLEEP_STEPS, seed=SEED)
    after = detach_lora(model).state_dict()
    changed = [name for name, weight in after.items() if not torch.equal(weight.cpu(), before[name])]
    assert changed == []


@pytest.mark.parametrize(("buffer", "lr", "total_steps"), [([], SLEEP_LR, 3), (BUFFER, 0.0, 3), (BUFFER, SLEEP_LR, 0)])
def test_sleep_rejects_settings_that_cannot_train(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    buffer: list[str],
    lr: float,
    total_steps: int,
) -> None:
    model = attach_lora(base_model, SEED)
    try:
        with pytest.raises(ValueError):
            sleep_consolidate(model, tokenizer, buffer, lr=lr, total_steps=total_steps, seed=SEED)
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
