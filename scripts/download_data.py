"""Download everything the experiments need.

    python scripts/download_data.py              # POPE/RePOPE annotations + 500 POPE images (~80 MB)
    python scripts/download_data.py --coco-ann   # + COCO 2014 instance annotations (~240 MB zip)
    python scripts/download_data.py --train-images   # + train2014 images listed in data/splits (run build_splits first)
"""
import argparse

import _common  # noqa: F401
from _common import cfg_path

import pandas as pd

from hallu.data import load_pope_annotations
from hallu.download import fetch_coco_annotations, fetch_coco_images, fetch_pope_annotations
from hallu.utils import load_yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/experiments.yaml")
ap.add_argument("--coco-ann", action="store_true")
ap.add_argument("--train-images", action="store_true")
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()
P = load_yaml(cfg_path(args.config))["paths"]

fetch_pope_annotations(cfg_path(P["annotations"]))
ann = load_pope_annotations(cfg_path(P["annotations"]))
print(ann.groupby(["source", "subset"]).agg(n=("key", "size"), yes=("label", "mean"), images=("image", "nunique")))
fetch_coco_images(ann["image"].unique(), "val2014", cfg_path(P["pope_images"]), args.workers)

if args.coco_ann:
    fetch_coco_annotations(cfg_path(P["coco_ann"]))

if args.train_images:
    names = set()
    for f in ("val.csv", "lora_train.csv"):
        names |= set(pd.read_csv(cfg_path(P["splits"]) / f, usecols=["image"])["image"])
    fetch_coco_images(names, "train2014", cfg_path(P["train_images"]), args.workers)
print("done")
