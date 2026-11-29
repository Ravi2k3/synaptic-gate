from typing import Optional

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import PreTrainedModel, PreTrainedTokenizerBase

LORA_RANK: int = 4
LORA_ALPHA: int = 2 * LORA_RANK
MAX_GRAD_NORM: float = 1.0
LORA_MARKER: str = "lora_"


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

    lora_weights = [weight for weight in model.parameters() if weight.requires_grad]
    optimizer = optimizer or make_optimizer(model, lr)
    losses: list[float] = []
    model.train()
    try:
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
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
