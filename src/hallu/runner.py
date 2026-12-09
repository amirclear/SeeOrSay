"""Resumable scoring of (items x views) with an on-disk cache.

Layout: results/scores/<run_tag>/<split>/<prompt>/<view>.csv
Each CSV holds one row per item key: key, delta, logit_yes, logit_no, yesno_mass.
Every downstream method (threshold control, VCD with any alpha, metrics, bootstrap) is computed
from these files, so the GPU is only needed once per (model, prompt, view).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from .corruptions import make_view
from .prompts import caption_messages, question_messages
from .utils import read_jsonl, write_jsonl

log = logging.getLogger(__name__)


def score_path(root, run_tag, split, prompt, view) -> Path:
    return Path(root) / run_tag / split / prompt / f"{view}.csv"


class ViewCache:
    """Keeps the transformed images of the current image only (items are processed sorted by image)."""

    def __init__(self, image_dir, vcd_step=500):
        self.image_dir = Path(image_dir)
        self.vcd_step = vcd_step
        self._key, self._img = None, None

    def get(self, image_name, view):
        if self._key != (image_name, view):
            with Image.open(self.image_dir / image_name) as im:
                self._img = make_view(im, view, image_name, self.vcd_step)
            self._key = (image_name, view)
        return self._img


def get_captions(scorer, images, view, image_dir, cache_file, batch_size=8, vcd_step=500) -> dict:
    cache_file = Path(cache_file)
    caps = {r["image"]: r["caption"] for r in read_jsonl(cache_file)} if cache_file.exists() else {}
    todo = [i for i in sorted(set(images)) if i not in caps]
    vc = ViewCache(image_dir, vcd_step)
    for s in tqdm(range(0, len(todo), batch_size), desc=f"captions {view}", leave=False):
        names = todo[s : s + batch_size]
        imgs = [vc.get(n, view) for n in names]
        for n, c in zip(names, scorer.generate([caption_messages() for _ in names], imgs)):
            caps[n] = c
        write_jsonl([{"image": k, "caption": v} for k, v in caps.items()], cache_file)
    return caps


def score_view(scorer, items: pd.DataFrame, view: str, prompt: str, out_path: Path, image_dir,
               batch_size: int = 8, flush_every: int = 20, caption_file=None, vcd_step: int = 500) -> pd.DataFrame:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out_path, usecols=["key"])["key"]) if out_path.exists() else set()
    todo = items[~items["key"].isin(done)].sort_values(["image", "key"])
    if todo.empty:
        return pd.read_csv(out_path)

    captions = None
    if prompt == "two_stage":
        # captions of the *base* view (VCD noise is applied to the question pass only)
        base_view = view[: -len("+vcd")] if view.endswith("+vcd") else view
        captions = get_captions(scorer, todo["image"], base_view, image_dir, caption_file, batch_size, vcd_step)

    vc = ViewCache(image_dir, vcd_step)
    buf = []
    rows = list(todo.itertuples(index=False))
    for b, s in enumerate(tqdm(range(0, len(rows), batch_size), desc=f"{prompt}/{view}", leave=False)):
        batch = rows[s : s + batch_size]
        msgs = [question_messages(r.text, prompt, captions[r.image] if captions else None) for r in batch]
        imgs = [vc.get(r.image, view) for r in batch]
        res = scorer.score(msgs, imgs)
        buf.append(pd.DataFrame({"key": [r.key for r in batch], **res}))
        if (b + 1) % flush_every == 0:
            _flush(buf, out_path)
            buf = []
    _flush(buf, out_path)
    return pd.read_csv(out_path)


def _flush(buf, path: Path):
    if not buf:
        return
    df = pd.concat(buf, ignore_index=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.6g")


def load_scores(root, run_tag, split, prompt, view) -> pd.DataFrame:
    p = score_path(root, run_tag, split, prompt, view)
    if not p.exists():
        raise FileNotFoundError(f"no scores at {p}")
    return pd.read_csv(p).drop_duplicates("key", keep="last")
