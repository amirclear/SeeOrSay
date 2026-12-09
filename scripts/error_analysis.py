"""E5: per-question error table with categories, plus a sample for manual inspection.

Categories (from COCO val2014 instance annotations):
  small_object      - positive question whose object covers < 1% of the image (largest instance)
  cooccurring_neg   - negative in the adversarial subset (object co-occurs with what is present)
  frequent_neg      - negative in the popular subset
  repope_changed    - POPE and RePOPE disagree on the label (or RePOPE dropped the question)

    python scripts/error_analysis.py --method baseline --view clean --n-sample 40
Outputs results/tables/e5_errors_<method>_<view>.csv and e5_sample_<method>_<view>.csv; the sample
has an empty 'note' column for the manual review.
"""
import argparse

import _common  # noqa: F401
from _common import cfg_path

import pandas as pd

from hallu.analysis import Evaluator, methods_from_config
from hallu.data import load_coco_instances, load_pope_annotations
from hallu.utils import load_yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/experiments.yaml")
ap.add_argument("--method", default="baseline")
ap.add_argument("--view", default="clean")
ap.add_argument("--n-sample", type=int, default=40)
ap.add_argument("--small", type=float, default=0.01)
args = ap.parse_args()

cfg = load_yaml(cfg_path(args.config))
P, A = cfg["paths"], cfg["analysis"]
test = load_pope_annotations(cfg_path(P["annotations"]))
val = pd.read_csv(cfg_path(P["splits"]) / "val.csv")
ev = Evaluator(cfg_path(P["scores"]), test, val, A["vcd_alphas"], A["alpha_criterion"], A["n_boot"], A["seed"])
m = next(x for x in methods_from_config(cfg) if x.name == args.method)
tau = ev.tau(m)
score = ev.score(m, "test", args.view)

file_names, objects, _ = load_coco_instances(cfg_path(P["coco_ann"]) / "instances_val2014.json")
area = {(file_names[i], o): a for i, objs in objects.items() for o, a in objs.items()}

pope = test[test.source == "pope"].drop_duplicates(["subset", "key"])
re_lab = test[test.source == "repope"].drop_duplicates("key").set_index("key")["label"]
df = pope.join(score.rename("score"), on="key")
df["pred"] = (df.score > tau).astype(int)
df["correct"] = df.pred == df.label
df["error"] = df.correct.map({True: "ok", False: None})
df.loc[~df.correct & (df.label == 0), "error"] = "false_yes"
df.loc[~df.correct & (df.label == 1), "error"] = "false_no"
df["area_frac"] = [area.get((i, o), 0.0) for i, o in zip(df.image, df.object)]
df["repope_label"] = df.key.map(re_lab)
df["small_object"] = (df.label == 1) & (df.area_frac < args.small)
df["cooccurring_neg"] = (df.label == 0) & (df.subset == "adversarial")
df["frequent_neg"] = (df.label == 0) & (df.subset == "popular")
df["repope_changed"] = df.repope_label.isna() | (df.repope_label != df.label)
df["correct_under_repope"] = df.pred == df.repope_label

out = cfg_path(P["tables"])
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / f"e5_errors_{args.method}_{args.view}.csv", index=False)

cats = ["small_object", "cooccurring_neg", "frequent_neg", "repope_changed"]
summary = pd.DataFrame([{"category": c, "n": int(df[c].sum()), "error_rate": 1 - df.loc[df[c], "correct"].mean()}
                        for c in cats] + [{"category": "all", "n": len(df), "error_rate": 1 - df.correct.mean()}])
print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
summary.to_csv(out / f"e5_summary_{args.method}_{args.view}.csv", index=False)

errors = df[~df.correct]
k = max(1, args.n_sample // 2)
sample = pd.concat([errors[errors.repope_changed].sample(min(k, int(errors.repope_changed.sum())), random_state=0),
                    errors[~errors.repope_changed].sample(min(k, int((~errors.repope_changed).sum())), random_state=0)])
sample.assign(note="")[["subset", "image", "text", "label", "repope_label", "pred", "score", "area_frac", "error",
                        "note"]].to_csv(out / f"e5_sample_{args.method}_{args.view}.csv", index=False)
print(f"wrote {len(sample)} errors for manual review")
