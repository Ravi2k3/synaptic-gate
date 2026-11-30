import random
from collections.abc import Sequence
from typing import Literal, Optional, Protocol, Union

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from synaptic_gate.evaluation import encode_answer
from synaptic_gate.records import AnchorExample

LORA_RANK: int = 4
LORA_ALPHA: int = 2 * LORA_RANK
MAX_GRAD_NORM: float = 1.0
LORA_MARKER: str = "lora_"
# Keeps the anchor shuffle off the buffer's seed, so equal sized sides never pair item i with item i.
ANCHOR_SEED_OFFSET: int = 10_007
StepKind = Literal["buffer", "anchor"]


def attach_lora(
    base_model: PreTrainedModel,
    seed: int,
) -> PeftModel:
    """Wraps the frozen base in a fresh rank 4 LoRA whose initial weights depend only on the seed."""
    torch.manual_seed(seed)
    config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules="all-linear", task_type="CAUSAL_LM")
    return get_peft_model(base_model, config).eval()


def detach_lora(model: PeftModel) -> PreTrainedModel:
    """Removes the adapter without merging it, handing back the untouched base model."""
    return model.unload()


def reset_lora(
    model: PeftModel,
    seed: int,
) -> PeftModel:
    return attach_lora(detach_lora(model), seed)


def make_optimizer(
    model: PeftModel,
    lr: float,
) -> torch.optim.AdamW:
    return torch.optim.AdamW([weight for weight in model.parameters() if weight.requires_grad], lr=lr)


def write_message(
    model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    lr: float,
    steps: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> list[float]:
    """Trains the LoRA on one message and returns the loss seen at each step.

    Without an optimizer each write gets a fresh AdamW, so one message's momentum stays out of the next.
    Passing one keeps its state across writes.
    """
    if lr <= 0 or steps < 1:
        raise ValueError(f"A write needs lr > 0 and steps >= 1, got lr={lr} and steps={steps}")
    if optimizer is not None and any(group["lr"] != lr for group in optimizer.param_groups):
        raise ValueError(f"The shared optimizer's lr differs from the write's lr={lr}")
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
    if input_ids.shape[1] < 2:
        raise ValueError(f"A write needs at least two tokens, got {input_ids.shape[1]} for {text!r}")

    return _train(model, optimizer or make_optimizer(model, lr), [(input_ids, input_ids)] * steps)


def consolidation_order(
    buffer_size: int,
    total_steps: int,
    seed: int,
) -> list[int]:
    """Buffer indices for each sleep step, one shuffled pass after another, cut at total_steps."""
    if buffer_size < 1 or total_steps < 1:
        raise ValueError(f"Sleep needs a buffer and steps, got buffer_size={buffer_size} and total_steps={total_steps}")
    rng = random.Random(seed)
    order: list[int] = []
    while len(order) < total_steps:
        single_pass = list(range(buffer_size))
        rng.shuffle(single_pass)
        order.extend(single_pass)
    return order[:total_steps]


def sleep_schedule(
    buffer_size: int,
    anchor_count: int,
    total_steps: int,
    seed: int,
) -> list[tuple[StepKind, int]]:
    """Which item each sleep step trains on, alternating buffer and anchor steps when both exist.

    Each side cycles through its own shuffled passes, so anchors take half the steps whatever the buffer size.
    An odd total gives the buffer the extra step. With one side empty, every step goes to the other.
    """
    if total_steps < 1 or (buffer_size < 1 and anchor_count < 1):
        raise ValueError(
            f"Sleep needs steps and something to train on, got buffer_size={buffer_size}, "
            f"anchor_count={anchor_count} and total_steps={total_steps}"
        )
    anchor_seed = seed + ANCHOR_SEED_OFFSET
    if anchor_count == 0:
        return [("buffer", index) for index in consolidation_order(buffer_size, total_steps, seed)]
    if buffer_size == 0:
        return [("anchor", index) for index in consolidation_order(anchor_count, total_steps, anchor_seed)]
    buffer_order = consolidation_order(buffer_size, (total_steps + 1) // 2, seed)
    anchor_order = consolidation_order(anchor_count, total_steps // 2, anchor_seed) if total_steps > 1 else []
    schedule: list[tuple[StepKind, int]] = []
    for step in range(total_steps):
        schedule.append(("buffer", buffer_order[step // 2]) if step % 2 == 0 else ("anchor", anchor_order[step // 2]))
    return schedule


class ChatTurn(Protocol):
    @property
    def question(self) -> str: ...

    @property
    def answer(self) -> str: ...


TrainingItem = Union[str, ChatTurn]


def encode_training_item(
    tokenizer: PreTrainedTokenizerBase,
    item: TrainingItem,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain text trains on every token, and a question and answer trains as a chat turn with the prompt masked."""
    if isinstance(item, str):
        input_ids = tokenizer(item, return_tensors="pt").input_ids
        return input_ids, input_ids
    return encode_answer(tokenizer, item.question, item.answer, end_turn=True)


def sleep_consolidate(
    model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    buffer: Sequence[TrainingItem],
    lr: float,
    total_steps: int,
    seed: int,
    replay: Sequence[AnchorExample] = (),
) -> list[float]:
    """Trains the LoRA over the sleep schedule with one AdamW, batch size 1, and returns each step's loss.

    Replay anchors train as chat turns with the prompt masked, alternating 50/50 with the buffer.
    """
    if lr <= 0:
        raise ValueError(f"Sleep needs lr > 0, got lr={lr}")
    schedule = sleep_schedule(len(buffer), len(replay), total_steps, seed)
    items: dict[StepKind, list[tuple[torch.Tensor, torch.Tensor]]] = {"buffer": [], "anchor": []}
    for kind, sources in (("buffer", buffer), ("anchor", replay)):
        for source in sources:
            input_ids, labels = encode_training_item(tokenizer, source)
            items[kind].append((input_ids.to(model.device), labels.to(model.device)))
    return _train(model, make_optimizer(model, lr), [items[kind][index] for kind, index in schedule])


def _train(
    model: PeftModel,
    optimizer: torch.optim.Optimizer,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
) -> list[float]:
    """One optimizer step per (input ids, labels) batch on the LoRA weights, leaving the model in eval mode."""
    lora_weights = [weight for weight in model.parameters() if weight.requires_grad]
    losses: list[float] = []
    model.train()
    try:
        for input_ids, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_weights, MAX_GRAD_NORM)
            optimizer.step()
            losses.append(loss.item())
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.eval()
    return losses


@torch.no_grad()
def lora_l2_norm(model: PeftModel) -> float:
    squares = [weight.float().pow(2).sum() for name, weight in model.named_parameters() if LORA_MARKER in name]
    if not squares:
        raise ValueError("The model holds no LoRA weights to measure")
    return torch.stack(squares).sum().sqrt().item()
