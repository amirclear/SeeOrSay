"""Compute and cache Yes/No logit margins for one model over prompts x views.

Examples
    python scripts/score.py --model qwen3vl-2b --split test --prompts plain --views clean
    python scripts/score.py --model qwen3vl-2b --split test --prompts plain conservative --views all
    python scripts/score.py --model qwen3vl-2b --split val  --prompts plain conservative two_stage
    python scripts/score.py --model qwen3vl-2b --adapter checkpoints/lora/qwen3vl-2b-lora-llm-s0 \
        --run-tag qwen3vl-2b-lora-llm-s0 --split test --prompts plain --views all
    python scripts/score.py --model qwen3vl-8b --load-in-4bit ...

--views: 'config' (the grid in configs/experiments.yaml), 'all' (clean + 25 corruptions), or names.
'+vcd' views are added for prompts listed in scoring.vcd_prompts unless --no-vcd.
"""
import argparse
import time

import _common  # noqa: F401
from _common import cfg_path

import pandas as pd

from hallu.corruptions import corruption_views
from hallu.data import load_pope_annotations, unique_items
from hallu.model import YesNoScorer
from hallu.runner import score_path, score_view
from hallu.utils import env_info, load_yaml, seed_everything, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/experiments.yaml")
ap.add_argument("--model", default="qwen3vl-2b", help="short name (qwen3vl-2b/4b/8b) or HF id")
ap.add_argument("--run-tag", default=None, help="folder name under results/scores (default: --model)")
ap.add_argument("--adapter", default=None, help="LoRA adapter directory")
ap.add_argument("--split", choices=["test", "val"], default="test")
ap.add_argument("--prompts", nargs="+", default=["plain"])
ap.add_argument("--views", nargs="+", default=["config"])
ap.add_argument("--no-vcd", action="store_true")
ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
ap.add_argument("--load-in-4bit", action="store_true")
ap.add_argument("--batch-size", type=int, default=None)
ap.add_argument("--limit", type=int, default=None, help="first N items only (smoke test)")
args = ap.parse_args()

cfg = load_yaml(cfg_path(args.config))
P, SC = cfg["paths"], cfg["scoring"]
run_tag = args.run_tag or args.model.split("/")[-1]
seed_everything(0)

if args.split == "test":
    items = unique_items(load_pope_annotations(cfg_path(P["annotations"])))
    image_dir = cfg_path(P["pope_images"])
else:
    items = pd.read_csv(cfg_path(P["splits"]) / "val.csv").drop_duplicates("key")
    image_dir = cfg_path(P["train_images"])
if args.limit:
    items = items[items.image.isin(sorted(items.image.unique())[: max(1, args.limit // 10)])].head(args.limit)
print(f"{len(items)} unique questions on {items.image.nunique()} images")


def expand(views, prompt):
    out = []
    for v in views:
        if v == "config":
            src = SC["test_views"][prompt] if args.split == "test" else SC["val_views"]
            out += expand(src, prompt)
        elif v in ("all", "corruptions"):
            out += (["clean"] if v == "all" else []) + corruption_views()
        else:
            out.append(v)
    return out


scorer = YesNoScorer(args.model, dtype=args.dtype, load_in_4bit=args.load_in_4bit, adapter=args.adapter)
root = cfg_path(P["scores"])
for prompt in args.prompts:
    views = list(dict.fromkeys(expand(args.views, prompt)))
    if prompt in SC["vcd_prompts"] and not args.no_vcd:
        views += [v + "+vcd" for v in views if not v.endswith("+vcd")]
    for view in views:
        t0 = time.time()
        out = score_path(root, run_tag, args.split, prompt, view)
        cap = root / run_tag / args.split / prompt / "captions" / f"{view}.jsonl"
        df = score_view(scorer, items, view, prompt, out, image_dir, args.batch_size or SC["batch_size"],
                        caption_file=cap, vcd_step=SC["vcd_step"])
        print(f"{prompt:>12} {view:<24} n={len(df)} yes-ratio={(df.delta > 0).mean():.3f} "
              f"yes/no mass={df.yesno_mass.mean():.3f}  {time.time() - t0:.0f}s")

write_json({"args": vars(args), "env": env_info(), "yes_ids": scorer.yes_ids.tolist(),
            "no_ids": scorer.no_ids.tolist()}, root / run_tag / args.split / "run_info.json")
