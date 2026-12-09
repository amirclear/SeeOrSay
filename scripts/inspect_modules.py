"""Check which Linear layers the LoRA target regexes hit (run once per transformers version).
Builds the model on the 'meta' device, so it needs no GPU and downloads only the config.

    python scripts/inspect_modules.py --model Qwen/Qwen3-VL-2B-Instruct
"""
import argparse
import re
from collections import Counter

import _common  # noqa: F401

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
args = ap.parse_args()

import torch  # noqa: E402
from accelerate import init_empty_weights  # noqa: E402
from transformers import AutoConfig, Qwen3VLForConditionalGeneration  # noqa: E402

from hallu.lora import TARGETS  # noqa: E402
from hallu.model import MODEL_IDS  # noqa: E402

cfg = AutoConfig.from_pretrained(MODEL_IDS.get(args.model, args.model))
with init_empty_weights():
    model = Qwen3VLForConditionalGeneration._from_config(cfg)
linear = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
print("Linear layer name patterns:")
for pat, c in Counter(re.sub(r"\.\d+\.", ".N.", n) for n in linear).most_common():
    print(f"  {c:4d}  {pat}")
for name, rx in TARGETS.items():
    hit = [n for n in linear if re.fullmatch(rx, n)]
    print(f"\n[{name}] matches {len(hit)} layers, e.g.:", *hit[:3], "...", *hit[-3:], sep="\n  ")
    assert hit, f"target regex {name} matches nothing - update hallu/lora.py"
