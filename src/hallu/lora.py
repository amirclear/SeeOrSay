"""LoRA fine-tuning on POPE-style yes/no questions.

Loss = cross-entropy of the first answer token ("Yes" / "No") over the full vocabulary, computed at
the same position the evaluation reads (last prompt token, plain prompt). This is ordinary SFT for
a one-token answer, and keeps training and evaluation exactly aligned.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .metrics import evaluate
from .prompts import question_messages
from .utils import env_info, write_json

# Regexes over module names (peft uses re.fullmatch). Verify with scripts/inspect_modules.py.
LLM = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
PROJECTOR = r".*visual\.(merger|deepstack_merger_list\.\d+)\.linear_fc[12]"
TARGETS = {"llm": LLM, "llm+projector": f"(?:{LLM})|(?:{PROJECTOR})"}


def _load(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def train_lora(scorer, train_df: pd.DataFrame, val_df: pd.DataFrame, image_dir, out_dir, target="llm",
               rank=16, alpha=32, dropout=0.05, lr=1e-4, epochs=1, batch_size=4, grad_accum=4,
               warmup_ratio=0.03, seed=0, eval_every=500, max_val=1500, log=print):
    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    image_dir, out_dir = Path(image_dir), Path(out_dir)
    model = scorer.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=TARGETS[target], bias="none"))
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable LoRA params: {n_lora/1e6:.2f}M (target={target})")
    scorer.model = model

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_df) / (batch_size * grad_accum))
    total = steps_per_epoch * epochs
    warm = max(1, int(warmup_ratio * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    base_dtype = next(p for p in model.parameters() if not p.requires_grad).dtype
    use_fp16 = base_dtype == torch.float16  # T4: fp16 autocast + grad scaling; H200: bf16, no scaler
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    yes, no = scorer.yes_id, scorer.no_id
    rng = np.random.default_rng(seed)
    history, step, t0 = [], 0, time.time()

    for epoch in range(epochs):
        order = rng.permutation(len(train_df))
        model.train()
        for b, s in enumerate(range(0, len(order), batch_size)):
            rows = train_df.iloc[order[s : s + batch_size]]
            inputs = scorer.encode([question_messages(t, "plain") for t in rows.text],
                                   [_load(image_dir / i) for i in rows.image]).to(scorer.device)
            target_ids = torch.tensor([yes if l == 1 else no for l in rows.label], device=scorer.device)
            with torch.autocast("cuda", dtype=base_dtype, enabled=base_dtype != torch.float32):
                logits = scorer.last_logits(inputs)
            loss = torch.nn.functional.cross_entropy(logits.float(), target_ids) / grad_accum
            scaler.scale(loss).backward()
            if (b + 1) % grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 20 == 0:
                    log(f"epoch {epoch} step {step}/{total} loss {loss.item() * grad_accum:.4f} "
                        f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s")
                if step % eval_every == 0 or step == total:
                    r = quick_eval(scorer, val_df, image_dir, batch_size * 2, max_val, seed)
                    history.append({"step": step, "epoch": epoch, **r})
                    log(f"  val acc {r['acc']:.4f} f1 {r['f1']:.4f} auroc {r['auroc']:.4f} yes {r['yes_ratio']:.3f}")
                    model.train()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    write_json({"target": target, "rank": rank, "alpha": alpha, "dropout": dropout, "lr": lr, "epochs": epochs,
                "batch_size": batch_size, "grad_accum": grad_accum, "seed": seed, "n_train": len(train_df),
                "trainable_params": n_lora, "history": history, "env": env_info()}, out_dir / "train_info.json")
    return history


def quick_eval(scorer, val_df, image_dir, batch_size=8, max_items=1500, seed=0):
    df = val_df.drop_duplicates("key")
    if len(df) > max_items:
        df = df.sample(max_items, random_state=seed)
    scorer.model.eval()
    deltas = []
    for s in range(0, len(df), batch_size):
        rows = df.iloc[s : s + batch_size]
        res = scorer.score([question_messages(t, "plain") for t in rows.text],
                           [_load(Path(image_dir) / i) for i in rows.image])
        deltas.append(res["delta"])
    return evaluate(df.label.values, np.concatenate(deltas), 0.0)
