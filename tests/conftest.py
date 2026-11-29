from collections.abc import Iterator

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

MODEL_ID: str = "Qwen/Qwen3.5-0.8B"


@pytest.fixture(scope="session")
def tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(MODEL_ID)


# One load for the whole session, since every GPU test file shares the same frozen base.
@pytest.fixture(scope="session")
def base_model() -> Iterator[PreTrainedModel]:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    yield model
    del model
    torch.cuda.empty_cache()
