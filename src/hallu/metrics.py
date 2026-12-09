"""Metrics and statistics. Pure numpy/scipy so they can be unit-tested without a GPU."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata


def binary_metrics(y, pred) -> dict:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    n = len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": n, "acc": (tp + tn) / n if n else np.nan, "precision": prec, "recall": rec, "f1": f1,
            "yes_ratio": (tp + fp) / n if n else np.nan, "fpr": fp / (fp + tn) if fp + tn else 0.0}


def auroc(y, score) -> float:
    """Threshold-free AUROC via the Mann-Whitney U statistic (ties get half credit)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate(y, score, tau: float = 0.0) -> dict:
    out = binary_metrics(y, np.asarray(score) > tau)
    out["auroc"] = auroc(y, score)
    out["tau"] = tau
    return out


def tune_threshold(score, y=None, mode: str = "yes50") -> float:
    """Threshold chosen on a *validation* set.

    yes50 - the median score, so that 50% of answers are 'yes' (POPE is balanced); needs no labels
    acc   - maximises accuracy (needs labels)
    f1    - maximises F1 (needs labels)
    """
    s = np.asarray(score, dtype=float)
    if mode == "yes50":
        return float(np.median(s))
    if y is None:
        raise ValueError(f"mode={mode} needs labels")
    y = np.asarray(y).astype(int)
    uniq = np.unique(s)
    cands = np.concatenate([[uniq[0] - 1.0], (uniq[:-1] + uniq[1:]) / 2, [uniq[-1] + 1.0]])
    key = "acc" if mode == "acc" else "f1"
    vals = [binary_metrics(y, s > t)[key] for t in cands]
    return float(cands[int(np.argmax(vals))])


def relative_drop(clean: float, corrupted: float) -> float:
    return (clean - corrupted) / clean if clean else np.nan


# --------------------------------------------------------------------------- statistics
def _groups(clusters):
    codes, _ = pd.factorize(pd.Series(np.asarray(clusters)))
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, bounds)


def _resample(groups, rng):
    """Resample whole clusters (images) with replacement; questions about one image are not independent."""
    pick = rng.integers(0, len(groups), size=len(groups))
    return np.concatenate([groups[k] for k in pick])


def bootstrap_ci(stat_fn, arrays: dict, clusters, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile CI of stat_fn(**arrays) under a cluster bootstrap. Returns (lo, hi)."""
    rng = np.random.default_rng(seed)
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    groups = _groups(clusters)
    stats = []
    for _ in range(n_boot):
        idx = _resample(groups, rng)
        stats.append(stat_fn(**{k: v[idx] for k, v in arrays.items()}))
    stats = np.asarray(stats, dtype=float)
    return float(np.nanpercentile(stats, 100 * alpha / 2)), float(np.nanpercentile(stats, 100 * (1 - alpha / 2)))


def paired_bootstrap_diff(stat_fn, y, score_a, score_b, clusters, n_boot: int = 1000, seed: int = 0):
    """stat(b) - stat(a) on the same items: point estimate, CI and a two-sided bootstrap p-value."""
    y, a, b = map(np.asarray, (y, score_a, score_b))
    point = stat_fn(y, b) - stat_fn(y, a)
    rng = np.random.default_rng(seed)
    groups = _groups(clusters)
    diffs = []
    for _ in range(n_boot):
        idx = _resample(groups, rng)
        diffs.append(stat_fn(y[idx], b[idx]) - stat_fn(y[idx], a[idx]))
    diffs = np.asarray(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(point), "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)),
            "p": float(min(1.0, p))}


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact McNemar test on paired correctness. b: only A right, c: only B right."""
    a = np.asarray(correct_a).astype(bool)
    b_ = np.asarray(correct_b).astype(bool)
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"only_a": b, "only_b": c, "p": float(p)}
