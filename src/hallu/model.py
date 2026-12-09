"""Qwen3-VL wrapper that returns the first-token Yes/No logit margin.

    delta = logsumexp(logits[yes variants]) - logsumexp(logits[no variants])

No text is generated for yes/no questions: one forward pass, logits of the last position only.
"""
from __future__ import annotations

import inspect
import logging

import numpy as np

log = logging.getLogger(__name__)

MODEL_IDS = {
    "qwen3vl-2b": "Qwen/Qwen3-VL-2B-Instruct",
    "qwen3vl-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen3vl-8b": "Qwen/Qwen3-VL-8B-Instruct",
}
YES_WORDS = ("Yes", "yes", " Yes", " yes", "YES")
NO_WORDS = ("No", "no", " No", " no", "NO")


def resolve_dtype(name: str):
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16  # T4 -> fp16
        return torch.float32
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def load_model(model_id: str, dtype: str = "auto", load_in_4bit: bool = False, attn_impl: str | None = None,
               device_map="auto"):
    import torch
    from transformers import AutoProcessor

    try:
        from transformers import Qwen3VLForConditionalGeneration
    except ImportError as e:  # pragma: no cover
        raise ImportError("Qwen3-VL needs a recent transformers (>= 4.57): pip install -U transformers") from e

    model_id = MODEL_IDS.get(model_id, model_id)
    torch_dtype = resolve_dtype(dtype)
    kwargs = dict(dtype=torch_dtype, device_map=device_map)
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"  # last position = next-token logits for every row
    return model, processor


def single_token_ids(tokenizer, words) -> list[int]:
    ids = set()
    for w in words:
        toks = tokenizer.encode(w, add_special_tokens=False)
        if len(toks) == 1:
            ids.add(toks[0])
    if not ids:
        raise RuntimeError(f"none of {words} is a single token")
    return sorted(ids)


class YesNoScorer:
    def __init__(self, model_id: str = "qwen3vl-2b", dtype: str = "auto", load_in_4bit: bool = False,
                 adapter: str | None = None, attn_impl: str | None = None, model=None, processor=None):
        import torch

        if model is None:
            model, processor = load_model(model_id, dtype, load_in_4bit, attn_impl)
            if adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter)
                if not load_in_4bit:
                    model = model.merge_and_unload()
        self.model = model.eval()
        self.processor = processor
        tok = processor.tokenizer
        self.yes_ids = torch.tensor(single_token_ids(tok, YES_WORDS))
        self.no_ids = torch.tensor(single_token_ids(tok, NO_WORDS))
        self.yes_id = tok.encode("Yes", add_special_tokens=False)[0]  # canonical training target
        self.no_id = tok.encode("No", add_special_tokens=False)[0]
        params = inspect.signature(self.model.forward).parameters
        self._extra = {"logits_to_keep": 1} if "logits_to_keep" in params else {}
        if not self._extra:
            log.warning("model.forward has no logits_to_keep; full logits will be materialised (more memory)")

    @property
    def device(self):
        return next(self.model.parameters()).device

    def encode(self, messages_list, images):
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in messages_list]
        return self.processor(text=texts, images=images, padding=True, return_tensors="pt")

    def last_logits(self, inputs):
        out = self.model(**inputs.to(self.device), **self._extra)
        return out.logits[:, -1, :].float()

    def margin_from_logits(self, logits):
        import torch

        yes = torch.logsumexp(logits[:, self.yes_ids.to(logits.device)], dim=-1)
        no = torch.logsumexp(logits[:, self.no_ids.to(logits.device)], dim=-1)
        logp = torch.log_softmax(logits, dim=-1)
        both = torch.cat([self.yes_ids, self.no_ids]).to(logits.device)
        mass = torch.logsumexp(logp[:, both], dim=-1).exp()  # sanity: is the answer in Yes/No format?
        return yes, no, mass

    def score(self, messages_list, images) -> dict[str, np.ndarray]:
        import torch

        with torch.inference_mode():
            logits = self.last_logits(self.encode(messages_list, images))
            yes, no, mass = self.margin_from_logits(logits)
        return {
            "delta": (yes - no).cpu().numpy(),
            "logit_yes": yes.cpu().numpy(),
            "logit_no": no.cpu().numpy(),
            "yesno_mass": mass.cpu().numpy(),
        }

    def generate(self, messages_list, images, max_new_tokens: int = 60) -> list[str]:
        import torch

        inputs = self.encode(messages_list, images).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return [s.strip() for s in self.processor.batch_decode(new, skip_special_tokens=True)]
