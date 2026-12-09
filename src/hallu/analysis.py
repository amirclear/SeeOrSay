"""From cached scores to experiment tables (E1-E4).

A *method* is a decision rule built on cached logit margins:
    score = delta(view)                                   prompting / LoRA / baseline
    score = (1 + a) * delta(view) - a * delta(view+vcd)   VCD
    answer 'yes'  iff  score > tau
alpha and tau are always chosen on the validation split (clean COCO train2014 images that are
disjoint from POPE and from the LoRA training pool), never on the test set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import metrics as M
from .runner import load_scores


@dataclass(frozen=True)
class Method:
    name: str
    run_tag: str
    prompt: str = "plain"
    vcd: bool = False
    tau: str = "zero"           # zero | yes50 | acc | f1  (tuned on clean validation)
    family: str = field(default="", compare=False)  # LoRA seeds share a family for mean +- std

    def __post_init__(self):
        if not self.family:
            object.__setattr__(self, "family", re.sub(r"[-_]s\d+$", "", self.name))


def methods_from_config(cfg: dict) -> list[Method]:
    return [Method(**m) for m in cfg["methods"]]


class Evaluator:
    def __init__(self, scores_root, test_labels: pd.DataFrame, val_labels: pd.DataFrame,
                 vcd_alphas=(0.0, 0.25, 0.5, 1.0, 2.0, 3.0), alpha_criterion: str = "acc",
                 n_boot: int = 1000, seed: int = 0):
        self.root = scores_root
        self.test = test_labels
        self.val = val_labels
        self.vcd_alphas = tuple(vcd_alphas)
        self.alpha_criterion = alpha_criterion
        self.n_boot = n_boot
        self.seed = seed
        self._raw, self._alpha, self._tau = {}, {}, {}

    # ------------------------------------------------------------------ scores
    def raw(self, run_tag, split, prompt, view) -> pd.Series:
        k = (run_tag, split, prompt, view)
        if k not in self._raw:
            self._raw[k] = load_scores(self.root, *k).set_index("key")["delta"]
        return self._raw[k]

    def alpha(self, m: Method) -> float:
        if not m.vcd:
            return 0.0
        k = (m.run_tag, m.prompt)
        if k not in self._alpha:
            d = self.raw(m.run_tag, "val", m.prompt, "clean")
            dn = self.raw(m.run_tag, "val", m.prompt, "clean+vcd")
            lab = self.val.drop_duplicates("key").set_index("key")["label"]
            keys = lab.index.intersection(d.index).intersection(dn.index)
            best, best_val = 0.0, -np.inf
            for a in self.vcd_alphas:
                s = (1 + a) * d[keys] - a * dn[keys]
                r = M.evaluate(lab[keys], s, 0.0)
                v = r["auroc"] if self.alpha_criterion == "auroc" else r[self.alpha_criterion]
                if v > best_val:
                    best, best_val = a, v
            self._alpha[k] = best
        return self._alpha[k]

    def score(self, m: Method, split: str, view: str) -> pd.Series:
        d = self.raw(m.run_tag, split, m.prompt, view)
        if not m.vcd:
            return d
        a = self.alpha(m)
        dn = self.raw(m.run_tag, split, m.prompt, view + "+vcd")
        keys = d.index.intersection(dn.index)
        return (1 + a) * d[keys] - a * dn[keys]

    def tau(self, m: Method) -> float:
        if m.tau == "zero":
            return 0.0
        if m not in self._tau:
            s = self.score(m, "val", "clean")
            lab = self.val.drop_duplicates("key").set_index("key")["label"]
            keys = lab.index.intersection(s.index)
            self._tau[m] = M.tune_threshold(s[keys].values, lab[keys].values, m.tau)
        return self._tau[m]

    # ------------------------------------------------------------------ evaluation
    def frame(self, m: Method, view: str, source: str, subset: str) -> pd.DataFrame:
        lab = self.test[(self.test.source == source) & (self.test.subset == subset)]
        if lab.empty:
            raise LookupError(f"no labels for {source}/{subset}")
        s = self.score(m, "test", view)
        df = lab.join(s.rename("score"), on="key", how="inner")
        missing = len(lab) - len(df)
        if missing:
            raise ValueError(f"{m.name}/{view}: {missing} {source}/{subset} items have no score")
        return df

    def evaluate(self, m: Method, view="clean", source="pope", subset="adversarial", ci=True) -> dict:
        df = self.frame(m, view, source, subset)
        tau = self.tau(m)
        out = {"method": m.name, "family": m.family, "run_tag": m.run_tag, "prompt": m.prompt, "vcd": m.vcd,
               "alpha": self.alpha(m), "tau_mode": m.tau, "view": view, "source": source, "subset": subset,
               **M.evaluate(df.label.values, df.score.values, tau)}
        if ci:
            for name, fn in [("f1", lambda y, s: M.binary_metrics(y, s > tau)["f1"]),
                             ("auroc", lambda y, s: M.auroc(y, s))]:
                lo, hi = M.bootstrap_ci(fn, {"y": df.label.values, "s": df.score.values}, df.image.values,
                                        self.n_boot, seed=self.seed)
                out[f"{name}_lo"], out[f"{name}_hi"] = lo, hi
        return out

    def table(self, methods, views=("clean",), sources=("pope", "repope"),
              subsets=("random", "popular", "adversarial"), ci=True) -> pd.DataFrame:
        rows = []
        for m in methods:
            for v in views:
                for src in sources:
                    for sub in subsets:
                        try:
                            rows.append(self.evaluate(m, v, src, sub, ci))
                        except (FileNotFoundError, LookupError) as e:
                            print(f"skip {m.name} {v} {src}/{sub}: {e}")
        return pd.DataFrame(rows)

    def compare(self, a: Method, b: Method, view="clean", source="pope", subset="adversarial") -> dict:
        """Is b better than a? Paired cluster bootstrap on AUROC/F1 and exact McNemar on correctness."""
        da = self.frame(a, view, source, subset)
        db = self.frame(b, view, source, subset).set_index("key").loc[da.key]
        y, sa, sb = da.label.values, da.score.values, db.score.values
        ta, tb = self.tau(a), self.tau(b)
        auc = M.paired_bootstrap_diff(lambda y_, s: M.auroc(y_, s), y, sa, sb, da.image.values,
                                      self.n_boot, self.seed)
        # F1 at each method's own threshold: shift scores so that both thresholds are 0
        f1 = M.paired_bootstrap_diff(lambda y_, s: M.binary_metrics(y_, s > 0)["f1"], y, sa - ta, sb - tb,
                                     da.image.values, self.n_boot, self.seed)
        mc = M.mcnemar_exact((sa > ta) == y, (sb > tb) == y)
        return {"a": a.name, "b": b.name, "view": view, "source": source, "subset": subset,
                "d_auroc": auc["diff"], "d_auroc_lo": auc["lo"], "d_auroc_hi": auc["hi"], "p_auroc": auc["p"],
                "d_f1": f1["diff"], "d_f1_lo": f1["lo"], "d_f1_hi": f1["hi"], "p_f1": f1["p"],
                "mcnemar_only_a": mc["only_a"], "mcnemar_only_b": mc["only_b"], "p_mcnemar": mc["p"]}


def add_relative_drop(df: pd.DataFrame, cols=("f1", "auroc")) -> pd.DataFrame:
    key = ["method", "source", "subset"]
    clean = df[df.view == "clean"].set_index(key)
    out = df.copy()
    for c in cols:
        ref = out.set_index(key).index.map(clean[c].to_dict())
        out[f"{c}_rel_drop"] = (np.asarray(ref, dtype=float) - out[c]) / np.asarray(ref, dtype=float)
    parsed = out.view.str.extract(r"^(?P<corruption>[a-z_]+)@(?P<severity>\d)$")
    out["corruption"] = parsed["corruption"].fillna("clean")
    out["severity"] = pd.to_numeric(parsed["severity"]).fillna(0).astype(int)
    return out


def seed_summary(df: pd.DataFrame, cols=("acc", "f1", "yes_ratio", "auroc")) -> pd.DataFrame:
    """mean +- std across methods of the same family (LoRA seeds)."""
    keys = [k for k in ("family", "view", "source", "subset") if k in df]
    g = df.groupby(keys)[list(cols)]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).join(g.size().rename("n_seeds"))
    return out.reset_index()
