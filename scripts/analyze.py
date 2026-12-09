"""Tables and figures for E1-E4 from cached scores.

    python scripts/analyze.py --exp e1 --run-tags qwen3vl-2b qwen3vl-4b
    python scripts/analyze.py --exp e2 e3 e4
Skips (with a message) whatever has not been scored yet.
"""
import argparse

import _common  # noqa: F401
from _common import cfg_path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from hallu.analysis import Evaluator, Method, add_relative_drop, methods_from_config, seed_summary  # noqa: E402
from hallu.corruptions import CORRUPTIONS, corruption_views  # noqa: E402
from hallu.data import load_pope_annotations  # noqa: E402
from hallu.utils import load_yaml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/experiments.yaml")
ap.add_argument("--exp", nargs="+", default=["e1", "e2", "e3", "e4"])
ap.add_argument("--run-tags", nargs="+", default=["qwen3vl-2b", "qwen3vl-4b"], help="models for E1")
ap.add_argument("--no-ci", action="store_true")
args = ap.parse_args()

cfg = load_yaml(cfg_path(args.config))
P, A = cfg["paths"], cfg["analysis"]
tables, figs = cfg_path(P["tables"]), cfg_path(P["figures"])
tables.mkdir(parents=True, exist_ok=True)
figs.mkdir(parents=True, exist_ok=True)

test = load_pope_annotations(cfg_path(P["annotations"]))
val = pd.read_csv(cfg_path(P["splits"]) / "val.csv")
ev = Evaluator(cfg_path(P["scores"]), test, val, A["vcd_alphas"], A["alpha_criterion"], A["n_boot"], A["seed"])
methods = methods_from_config(cfg)
ci = not args.no_ci


def available(ms, view="clean"):
    out = []
    for m in ms:
        try:
            ev.score(m, "test", view)
            if m.vcd or m.tau != "zero":
                ev.tau(m), ev.alpha(m)  # needs val scores
            out.append(m)
        except FileNotFoundError as e:
            print(f"[skip] {m.name}: {e}")
    return out


def save(df, name):
    df.to_csv(tables / f"{name}.csv", index=False, float_format="%.4f")
    print(f"\n== {name} ==")
    cols = [c for c in ["method", "view", "source", "subset", "acc", "f1", "yes_ratio", "auroc", "tau", "alpha"]
            if c in df]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if "e1" in args.exp:
    base = available([Method(name=t, run_tag=t) for t in args.run_tags])
    save(ev.table(base, ci=ci), "e1_baseline")

if "e2" in args.exp or "e3" in args.exp:
    ms = available(methods)
    clean = ev.table(ms, ci=ci)
    save(clean, "e2_methods_clean")
    if any(m.family != m.name for m in ms):
        save(seed_summary(clean), "e2_lora_seed_summary")

if "e3" in args.exp:
    ms = {m.name: m for m in available(methods)}
    rows = []
    for ref in ("baseline", "threshold_ctrl"):
        if ref not in ms:
            continue
        for m in ms.values():
            if m.name == ref:
                continue
            for src in ("pope", "repope"):
                for sub in ("random", "popular", "adversarial"):
                    rows.append(ev.compare(ms[ref], m, "clean", src, sub))
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(tables / "e3_calibration_vs_grounding.csv", index=False, float_format="%.4g")
        print("\n== e3 (b minus a; d_auroc != 0 means discrimination changed, not just the threshold) ==")
        print(df[["a", "b", "source", "subset", "d_auroc", "d_auroc_lo", "d_auroc_hi", "d_f1", "p_mcnemar"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

if "e4" in args.exp:
    views = ["clean"] + corruption_views()
    rows = []
    for m in methods:
        for v in views:
            try:
                rows += [ev.evaluate(m, v, src, "adversarial", ci=False) for src in ("pope", "repope")]
            except FileNotFoundError:
                pass
    if rows:
        df = add_relative_drop(pd.DataFrame(rows))
        save(df, "e4_robustness")
        for src in ("pope", "repope"):
            for metric in ("f1", "auroc", "yes_ratio"):
                fig, axes = plt.subplots(1, len(CORRUPTIONS), figsize=(4 * len(CORRUPTIONS), 3.4), sharey=True)
                d = df[df.source == src]
                for ax, c in zip(axes, CORRUPTIONS):
                    for name, g in d.groupby("method"):
                        g = pd.concat([g[g.view == "clean"], g[g.corruption == c]]).sort_values("severity")
                        if len(g) > 1:
                            ax.plot(g.severity, g[metric], marker="o", label=name)
                    ax.set_title(c)
                    ax.set_xlabel("severity")
                    ax.grid(alpha=0.3)
                axes[0].set_ylabel(metric)
                axes[-1].legend(fontsize=7, loc="best")
                fig.suptitle(f"{metric} vs corruption severity ({src}, adversarial)")
                fig.tight_layout()
                fig.savefig(figs / f"e4_{metric}_{src}.png", dpi=150)
                plt.close(fig)
print("\nalphas chosen on val:", ev._alpha, "\nthresholds chosen on val:", {k.name: v for k, v in ev._tau.items()})
