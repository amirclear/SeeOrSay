"""Build the validation set and the LoRA training set from COCO train2014 (POPE-style questions).

POPE test images are val2014, so neither split can leak into evaluation. The two splits use
disjoint train2014 images. Needs: python scripts/download_data.py --coco-ann
"""
import argparse

import _common  # noqa: F401
from _common import cfg_path

from hallu.data import build_pope_style, cooccurrence_stats, load_coco_instances, split_image_ids
from hallu.utils import load_yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/experiments.yaml")
args = ap.parse_args()
cfg = load_yaml(cfg_path(args.config))
P, S = cfg["paths"], cfg["splits"]

file_names, objects, cats = load_coco_instances(cfg_path(P["coco_ann"]) / "instances_train2014.json")
stats = cooccurrence_stats(objects)
eligible = [i for i, o in objects.items() if len(o) >= S["min_objects"]]
val_ids, train_ids = split_image_ids(eligible, S["n_val_images"], S["n_train_images"], S["seed"])
assert not set(val_ids) & set(train_ids)

out = cfg_path(P["splits"])
out.mkdir(parents=True, exist_ok=True)
for name, ids, seed in [("val", val_ids, S["seed"]), ("lora_train", train_ids, S["seed"] + 1)]:
    df = build_pope_style(ids, file_names, objects, cats, n_pos=S["n_pos"], min_objects=S["min_objects"],
                          seed=seed, stats=stats)
    df.to_csv(out / f"{name}.csv", index=False)
    print(name, len(df), "questions,", df.image.nunique(), "images, yes-ratio", round(df.label.mean(), 3))
