"""POPE / RePOPE loading and a POPE-style question builder for COCO.

POPE and RePOPE annotation files (from github.com/YanNeu/RePOPE/annotations) are JSONL despite
the .json extension, one record per line:
    {"question_id": 1, "image": "COCO_val2014_000000310196.jpg",
     "text": "Is there a snowboard in the image?", "label": "yes"}

Model scores are keyed by (image, question text), not question_id, so that one forward pass
serves every subset and both label sources (POPE and RePOPE) that contain the same question.
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

POPE_SUBSETS = ("random", "popular", "adversarial")
LABEL_SOURCES = ("pope", "repope")
QUESTION_TEMPLATE = "Is there a {} in the image?"  # POPE's template (always "a")
_Q_RE = re.compile(r"^\s*Is there an? (.+?) in the image\?\s*$", re.IGNORECASE)


def parse_object(text: str) -> str | None:
    m = _Q_RE.match(text)
    return m.group(1).strip().lower() if m else None


def item_key(image: str, text: str) -> str:
    return f"{image}||{text.strip()}"


# --------------------------------------------------------------------------- POPE / RePOPE
def load_annotation_file(path: str | Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["label_raw"] = df["label"].astype(str).str.strip().str.lower()
    bad = ~df["label_raw"].isin(["yes", "no"])
    if bad.any():
        log.warning("%s: dropping %d rows with labels %s", path, bad.sum(), sorted(df.loc[bad, "label_raw"].unique()))
        df = df[~bad].copy()
    df["label"] = (df["label_raw"] == "yes").astype(int)
    df["object"] = df["text"].map(parse_object)
    df["key"] = [item_key(i, t) for i, t in zip(df["image"], df["text"])]
    return df[["question_id", "image", "text", "object", "label", "key"]]


def load_pope_annotations(ann_dir: str | Path, sources=LABEL_SOURCES, subsets=POPE_SUBSETS) -> pd.DataFrame:
    """All label sources x subsets in one long table (columns: source, subset, ...)."""
    ann_dir = Path(ann_dir)
    frames = []
    for source in sources:
        for subset in subsets:
            path = ann_dir / f"coco_{source}_{subset}.json"
            if not path.exists():
                raise FileNotFoundError(f"{path} missing - run scripts/download_data.py")
            df = load_annotation_file(path)
            df.insert(0, "subset", subset)
            df.insert(0, "source", source)
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def unique_items(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (image, question) - what actually needs a forward pass."""
    return df.drop_duplicates("key")[["key", "image", "text", "object"]].reset_index(drop=True)


# --------------------------------------------------------------------------- COCO builder
def load_coco_instances(path: str | Path):
    """Return (file_names, objects) where objects[image_id] = {category_name: largest area fraction}."""
    with open(path, encoding="utf-8") as f:
        coco = json.load(f)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}
    file_names = {i: im["file_name"] for i, im in images.items()}
    objects: dict[int, dict[str, float]] = defaultdict(dict)
    for ann in coco["annotations"]:
        im = images[ann["image_id"]]
        frac = ann["area"] / float(im["width"] * im["height"])
        name = cats[ann["category_id"]]
        objects[ann["image_id"]][name] = max(frac, objects[ann["image_id"]].get(name, 0.0))
    return file_names, dict(objects), sorted(cats.values())


def cooccurrence_stats(objects: dict[int, dict[str, float]]):
    freq = Counter()
    co = defaultdict(Counter)
    for objs in objects.values():
        names = list(objs)
        freq.update(names)
        for a in names:
            for b in names:
                if a != b:
                    co[a][b] += 1
    return freq, co


def build_pope_style(
    image_ids,
    file_names: dict,
    objects: dict,
    categories: list[str],
    n_pos: int = 3,
    min_objects: int = 3,
    subsets=POPE_SUBSETS,
    seed: int = 0,
    stats=None,
) -> pd.DataFrame:
    """POPE-style balanced yes/no questions: n_pos positives and as many negatives per image.

    random      - negatives drawn uniformly from absent categories
    popular     - the most frequent absent categories (frequency over the whole annotation file)
    adversarial - absent categories that co-occur most with the image's present objects
    """
    rng = np.random.default_rng(seed)
    freq, co = stats if stats is not None else cooccurrence_stats(objects)
    by_freq = [c for c, _ in freq.most_common()]
    rows = []
    for image_id in image_ids:
        objs = objects.get(image_id, {})
        if len(objs) < min_objects:
            continue
        present = sorted(objs)
        pos = list(rng.choice(present, size=min(n_pos, len(present)), replace=False))
        absent = [c for c in categories if c not in objs]
        n_neg = len(pos)
        image = file_names[image_id]
        for subset in subsets:
            if subset == "random":
                neg = list(rng.choice(absent, size=n_neg, replace=False))
            elif subset == "popular":
                neg = [c for c in by_freq if c not in objs][:n_neg]
            elif subset == "adversarial":
                score = Counter()
                for p in present:
                    score.update(co[p])
                ranked = sorted(absent, key=lambda c: (-score[c], -freq[c], c))
                neg = ranked[:n_neg]
            else:
                raise ValueError(subset)
            for obj, label in [(o, 1) for o in pos] + [(o, 0) for o in neg]:
                text = QUESTION_TEMPLATE.format(obj)
                rows.append(
                    dict(subset=subset, image=image, image_id=int(image_id), text=text, object=obj,
                         label=label, area_frac=float(objs.get(obj, 0.0)), key=item_key(image, text))
                )
    return pd.DataFrame(rows)


def split_image_ids(image_ids, n_val: int, n_train: int, seed: int = 0):
    """Disjoint val / LoRA-train pools drawn from train2014 (POPE test images are val2014)."""
    ids = np.array(sorted(image_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    return ids[:n_val].tolist(), ids[n_val : n_val + n_train].tolist()
