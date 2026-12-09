"""LoRA on POPE-style yes/no questions from COCO train2014.

    python scripts/train_lora.py --model qwen3vl-2b --target llm --seed 0
    python scripts/train_lora.py --model qwen3vl-2b --target llm+projector --seed 0   # E6
Then score with:
    python scripts/score.py --model qwen3vl-2b --adapter checkpoints/lora/qwen3vl-2b-lora-llm-s0 \
        --run-tag qwen3vl-2b-lora-llm-s0 --split test --prompts plain --views config
"""
import argparse

import _common  # noqa: F401
from _common import cfg_path

import pandas as pd

from hallu.lora import TARGETS, train_lora
from hallu.model import YesNoScorer
from hallu.utils import load_yaml, seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/experiments.yaml")
ap.add_argument("--model", default="qwen3vl-2b")
ap.add_argument("--target", choices=list(TARGETS), default="llm")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
ap.add_argument("--max-examples", type=int, default=None)
ap.add_argument("--out", default=None)
for k in ("rank", "alpha", "epochs", "batch_size", "grad_accum"):
    ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=None)
ap.add_argument("--lr", type=float, default=None)
args = ap.parse_args()

cfg = load_yaml(cfg_path(args.config))
P, L = cfg["paths"], dict(cfg["lora"])
for k in ("rank", "alpha", "epochs", "batch_size", "grad_accum", "lr"):
    if getattr(args, k) is not None:
        L[k] = getattr(args, k)
seed_everything(args.seed)

train = pd.read_csv(cfg_path(P["splits"]) / "lora_train.csv").drop_duplicates("key")
n = args.max_examples or L["max_examples"]
if n and len(train) > n:
    train = train.sample(n, random_state=args.seed)
val = pd.read_csv(cfg_path(P["splits"]) / "val.csv")
print(f"train {len(train)} questions ({train.image.nunique()} images), yes-ratio {train.label.mean():.3f}")

tag = f"{args.model.split('/')[-1]}-lora-{args.target.replace('+', '-')}-s{args.seed}"
out = cfg_path(args.out or f"checkpoints/lora/{tag}")
scorer = YesNoScorer(args.model, dtype=args.dtype)
train_lora(scorer, train, val, cfg_path(P["train_images"]), out, target=args.target, rank=L["rank"],
           alpha=L["alpha"], dropout=L["dropout"], lr=L["lr"], epochs=L["epochs"], batch_size=L["batch_size"],
           grad_accum=L["grad_accum"], warmup_ratio=L["warmup_ratio"], seed=args.seed)
print("saved adapter to", out, "\nrun tag for scoring:", tag)
