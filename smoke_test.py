import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID: str = "Qwen/Qwen3.5-0.8B"
LORA_RANK: int = 4
PROMPT: str = "In one sentence, what is continual learning?"
MAX_NEW_TOKENS: int = 64
BYTES_PER_MB: int = 1024**2


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so torch was installed without GPU support")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    lora_config = LoraConfig(r=LORA_RANK, lora_alpha=2 * LORA_RANK, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    messages: list[dict[str, str]] = [{"role": "user", "content": PROMPT}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
    ).to("cuda")
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    response = tokenizer.decode(output_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    print(f"Response: {response.strip()}")
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / BYTES_PER_MB:.0f} MB")


if __name__ == "__main__":
    main()
