"""Model backends. Each returns text plus the numbers the cost table needs.

hf          : Qwen2.5-VL loaded with transformers on the local GPU (default)
openai      : any OpenAI-compatible endpoint, e.g. `vllm serve` on RunPod or a
              commercial API. Set OPENAI_BASE_URL / OPENAI_API_KEY in the environment.
dry         : no model; returns a fixed answer so the pipeline can be tested on CPU
"""
from __future__ import annotations

import base64
import os
import time
from dataclasses import dataclass
from pathlib import Path

from prompts import SYSTEM, user_text


@dataclass
class Output:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


class DryRun:
    name = "dry"

    def generate(self, question: str, doc_text: str | None, images: list[Path]) -> Output:
        return Output('{"answer": "0", "scale": ""}', 0, 0, 0.0)


class HFQwenVL:
    """dtype: "bf16" | "fp16" | "fp32" | "auto" (bf16 on Ampere or newer, else fp32).
    quant: "none" | "4bit" (bitsandbytes NF4; the vision tower stays unquantized).
    On a T4 (no native bf16) fp16 can give NaN or garbage with Qwen-VL, so "auto"
    picks fp32 there; 4-bit 7B plus an fp32 vision tower fits on one 16GB T4.
    """

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 max_new_tokens: int = 512, max_pixels: int = 1280 * 28 * 28,
                 dtype: str = "auto", quant: str = "none", adapter: str | None = None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if dtype == "auto":
            ampere = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
            dtype = "bf16" if ampere else "fp32"
        tdtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        kw = {"dtype": tdtype, "device_map": "auto", "attn_implementation": "sdpa"}
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=tdtype, llm_int8_skip_modules=["visual", "lm_head"])
        elif quant != "none":
            raise ValueError(f"unknown quant: {quant}")

        self.name = model_id + ("" if quant == "none" else f"-{quant}") + f"-{dtype}"
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kw)
        # max_pixels caps image tokens; keep it fixed across runs and report it
        self.processor = AutoProcessor.from_pretrained(model_id, max_pixels=max_pixels)
        self.max_new_tokens = max_new_tokens
        if adapter:  # LoRA adapter from scripts/train_dpo.py
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
            self.name += "+" + Path(adapter).name

    def generate(self, question: str, doc_text: str | None, images: list[Path]) -> Output:
        from qwen_vl_utils import process_vision_info

        content = [{"type": "image", "image": f"file://{Path(p).resolve()}"} for p in images]
        content.append({"type": "text", "text": user_text(question, doc_text)})
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": content},
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[prompt], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors="pt").to(self.model.device)
        n_in = int(inputs["input_ids"].shape[1])
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        new_tokens = out[0, n_in:]
        text = self.processor.decode(new_tokens, skip_special_tokens=True)
        return Output(text, n_in, int(new_tokens.shape[0]), latency)


class OpenAICompat:
    def __init__(self, model_id: str, max_new_tokens: int = 512, **_ignored):
        from openai import OpenAI

        self.client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"),
                             api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
        self.name = model_id
        self.max_new_tokens = max_new_tokens

    @staticmethod
    def _img(p: Path) -> dict:
        b64 = base64.b64encode(Path(p).read_bytes()).decode()
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}

    def generate(self, question: str, doc_text: str | None, images: list[Path]) -> Output:
        content = [self._img(p) for p in images]
        content.append({"type": "text", "text": user_text(question, doc_text)})
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(
            model=self.name, temperature=0, max_tokens=self.max_new_tokens,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
        )
        latency = time.perf_counter() - t0
        u = r.usage
        return Output(r.choices[0].message.content or "",
                      getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0), latency)


def load_backend(kind: str, model_id: str | None = None, **kw):
    if kind == "dry":
        return DryRun()
    if kind == "hf":
        return HFQwenVL(model_id or "Qwen/Qwen2.5-VL-7B-Instruct", **kw)
    if kind == "openai":
        if not model_id:
            raise ValueError("--model is required for the openai backend")
        return OpenAICompat(model_id, **kw)
    raise ValueError(f"unknown backend: {kind}")
