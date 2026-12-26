"""Small DPO toolkit for Qwen2.5-VL on page images (stage 3, small version).

Everything here is plain PyTorch + transformers + peft, so the loss is visible:

  loss = -log sigmoid( beta * [ (log pi(y_w|x) - log ref(y_w|x)) - (log pi(y_l|x) - log ref(y_l|x)) ] )

The reference model is the same base model with the LoRA adapter switched off
(peft's disable_adapter), so only one copy of the weights sits in GPU memory.
"""
from __future__ import annotations

import math
from pathlib import Path

from prompts import SYSTEM, user_text

# LoRA only on the language model; the vision tower's MLP uses the same layer
# names (gate_proj/up_proj/down_proj), so "visual" is excluded explicitly.
LORA_TARGET = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def messages_for(question: str, doc_text: str | None, images: list[Path]) -> list[dict]:
    content = [{"type": "image", "image": f"file://{Path(p).resolve()}"} for p in images]
    content.append({"type": "text", "text": user_text(question, doc_text)})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def load_model(model_id: str, quant: str = "4bit", dtype: str = "auto", max_pixels: int = 1024 * 28 * 28,
               device_map=None, train: bool = False, adapter: str | None = None,
               lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    """Load Qwen2.5-VL (optionally 4-bit) and, for training, wrap it with a fresh LoRA adapter."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if dtype == "auto":
        ampere = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        dtype = "bf16" if ampere else "fp32"
    tdtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    if device_map is None:
        device_map = {"": 0} if torch.cuda.is_available() else {"": "cpu"}
    kw = {"dtype": tdtype, "device_map": device_map, "attn_implementation": "sdpa"}
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=tdtype, llm_int8_skip_modules=["visual", "lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    processor = AutoProcessor.from_pretrained(model_id, max_pixels=max_pixels)

    if adapter and not train:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    if train:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if quant == "4bit":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        if adapter:  # keep training an existing adapter (e.g. DPO on top of an SFT adapter)
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        else:
            cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                             target_modules=LORA_TARGET, task_type="CAUSAL_LM")
            model = get_peft_model(model, cfg)
    return model, processor


def encode(processor, msgs: list[dict], completion: str | None = None):
    """Tokenize the prompt (and a completion after it). Returns inputs and the prompt length."""
    from qwen_vl_utils import process_vision_info

    prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(msgs)
    kw = {"images": images or None, "videos": videos or None, "padding": True, "return_tensors": "pt"}
    p = processor(text=[prompt], **kw)
    n_prompt = int(p["input_ids"].shape[1])
    if completion is None:
        return p, n_prompt
    full = processor(text=[prompt + completion + "<|im_end|>"], **kw)
    return full, n_prompt


def completion_logprob(model, inputs, n_prompt: int):
    """Sum of log-probabilities of the completion tokens (everything after the prompt)."""
    import torch

    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    out = model(**inputs, use_cache=False)
    # only the completion positions: the full-vocabulary softmax over a ~1,200-token page prompt
    # would cost about 0.7 GB of fp32 memory for nothing
    logits = out.logits[:, n_prompt - 1:-1, :].float()
    target = inputs["input_ids"][:, n_prompt:]
    logp = torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return logp.sum()


def dpo_loss(pc, pr, rc, rr, beta: float = 0.1):
    """pc/pr: policy log-probs of chosen/rejected; rc/rr: reference log-probs."""
    import torch.nn.functional as F

    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin), margin.detach()


def cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * t))
