"""CPU tests: no model, no downloads."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hallu import metrics as M  # noqa: E402
from hallu.analysis import Evaluator, Method, add_relative_drop, seed_summary  # noqa: E402
from hallu.corruptions import (CORRUPTIONS, SEVERITIES, apply_corruption, corruption_views, make_view,  # noqa: E402
                               parse_view)
from hallu.data import build_pope_style, item_key, load_annotation_file, parse_object, split_image_ids  # noqa: E402
from hallu.prompts import question_messages  # noqa: E402


# ------------------------------------------------------------------ metrics
def test_binary_metrics():
    r = M.binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert r["acc"] == 0.5 and r["precision"] == 0.5 and r["recall"] == 0.5 and r["yes_ratio"] == 0.5


def test_auroc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(y, 1.0), 1)  # rounding creates ties
    pos, neg = s[y == 1], s[y == 0]
    brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    assert M.auroc(y, s) == pytest.approx(brute)
    assert M.auroc([1, 1, 0], [3, 2, 1]) == 1.0


def test_auroc_invariant_to_threshold_shift_but_f1_is_not():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = rng.normal(y, 1.0)
    assert M.auroc(y, s) == pytest.approx(M.auroc(y, s - 2.0))
    assert M.evaluate(y, s)["f1"] != M.evaluate(y, s - 2.0)["f1"]


def test_tune_threshold():
    s = np.arange(10.0)
    assert M.tune_threshold(s, mode="yes50") == 4.5
    y = (s >= 6).astype(int)
    t = M.tune_threshold(s, y, "acc")
    assert 5 < t < 6 and M.binary_metrics(y, s > t)["acc"] == 1.0


def test_mcnemar():
    a = np.array([1] * 20 + [0] * 0 + [1] * 50, bool)
    b = np.array([0] * 20 + [1] * 0 + [1] * 50, bool)
    r = M.mcnemar_exact(a, b)
    assert r["only_a"] == 20 and r["only_b"] == 0 and r["p"] < 1e-5
    assert M.mcnemar_exact(a, a)["p"] == 1.0


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    s = rng.normal(y, 1.0)
    clusters = np.repeat(np.arange(100), 4)
    lo, hi = M.bootstrap_ci(lambda y, s: M.auroc(y, s), {"y": y, "s": s}, clusters, n_boot=200)
    assert lo < M.auroc(y, s) < hi
    d = M.paired_bootstrap_diff(lambda y_, s_: M.auroc(y_, s_), y, s, s + 0.0, clusters, n_boot=50)
    assert d["diff"] == 0.0


# ------------------------------------------------------------------ corruptions
@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_corruptions_shape_determinism_and_monotone(img, name):
    diffs = []
    for sev in SEVERITIES:
        a = apply_corruption(img, name, sev, seed=3)
        b = apply_corruption(img, name, sev, seed=3)
        assert a.size == img.size and a.mode == "RGB"
        assert np.array_equal(np.asarray(a), np.asarray(b))
        diffs.append(np.abs(np.asarray(a, float) - np.asarray(img, float)).mean())
    assert diffs[-1] > diffs[0] > 0  # stronger severity -> larger change


def test_views(img):
    assert parse_view("clean") == (None, None, False)
    assert parse_view("jpeg@2+vcd") == ("jpeg", 2, True)
    assert len(corruption_views()) == 25
    a = make_view(img, "gaussian_noise@3+vcd", "x.jpg")
    assert np.array_equal(np.asarray(a), np.asarray(make_view(img, "gaussian_noise@3+vcd", "x.jpg")))
    assert np.array_equal(np.asarray(make_view(img, "clean", "x.jpg")), np.asarray(img))


# ------------------------------------------------------------------ data
def test_parse_object():
    assert parse_object("Is there a dining table in the image?") == "dining table"
    assert parse_object("Is there an apple in the image?") == "apple"
    assert parse_object("What color?") is None


def test_load_annotation_file(tmp_path):
    p = tmp_path / "coco_pope_random.json"
    rows = [{"question_id": 1, "image": "a.jpg", "text": "Is there a car in the image?", "label": "yes"},
            {"question_id": 2, "image": "a.jpg", "text": "Is there a dog in the image?", "label": "no"},
            {"question_id": 3, "image": "a.jpg", "text": "Is there a cat in the image?", "label": "unsure"}]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    df = load_annotation_file(p)
    assert list(df.label) == [1, 0] and df.key[0] == item_key("a.jpg", "Is there a car in the image?")


def test_build_pope_style_balanced_and_correct():
    cats = [f"c{i}" for i in range(20)]
    rng = np.random.default_rng(0)
    objects = {i: {c: 0.05 for c in rng.choice(cats, 4, replace=False)} for i in range(50)}
    names = {i: f"img{i}.jpg" for i in objects}
    df = build_pope_style(list(objects), names, objects, cats, seed=0)
    for (sub, img), g in df.groupby(["subset", "image"]):
        present = set(objects[g.image_id.iloc[0]])
        assert g.label.sum() == 3 and (g.label == 0).sum() == 3
        assert set(g[g.label == 1].object) <= present
        assert not set(g[g.label == 0].object) & present
    v, t = split_image_ids(range(100), 10, 50)
    assert len(v) == 10 and len(t) == 50 and not set(v) & set(t)


def test_prompts():
    m = question_messages("Is there a car in the image?", "plain")
    assert m[0]["content"][0] == {"type": "image"}
    m2 = question_messages("Is there a car in the image?", "two_stage", caption="A street.")
    assert [x["role"] for x in m2] == ["user", "assistant", "user"]
    with pytest.raises(ValueError):
        question_messages("q", "two_stage")


# ------------------------------------------------------------------ analysis on synthetic cached scores
def _write(root, run, split, prompt, view, keys, delta):
    p = Path(root) / run / split / prompt / f"{view}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"key": keys, "delta": delta, "logit_yes": 0, "logit_no": 0, "yesno_mass": 1}).to_csv(p, index=False)


def test_evaluator_end_to_end(tmp_path):
    rng = np.random.default_rng(0)

    def labels(n_img, prefix):
        rows = []
        for i in range(n_img):
            for j in range(6):
                rows.append({"image": f"{prefix}{i}.jpg", "text": f"Is there a o{j} in the image?", "label": int(j < 3)})
        df = pd.DataFrame(rows)
        df["key"] = [item_key(a, b) for a, b in zip(df.image, df.text)]
        return df

    test = labels(60, "t")
    test = pd.concat([test.assign(source=s, subset=b) for s in ("pope", "repope") for b in ("random", "adversarial")])
    val = labels(40, "v").assign(subset="random")
    for split, df in (("test", test.drop_duplicates("key")), ("val", val)):
        y = df.label.values
        clean = rng.normal(2 * y - 1, 1.0) + 1.5        # biased towards yes
        noisy = rng.normal(0, 1.0, len(y)) + 1.5        # VCD distorted view: no visual evidence
        _write(tmp_path, "m", split, "plain", "clean", df.key, clean)
        _write(tmp_path, "m", split, "plain", "clean+vcd", df.key, noisy)
        _write(tmp_path, "m", split, "plain", "jpeg@3", df.key, clean * 0.5)
    ev = Evaluator(tmp_path, test, val, n_boot=50)
    base, ctrl = Method("baseline", "m"), Method("threshold_ctrl", "m", tau="yes50")
    vcd = Method("vcd", "m", vcd=True)
    rb, rc = ev.evaluate(base, subset="random"), ev.evaluate(ctrl, subset="random")
    assert rb["yes_ratio"] > 0.6 and abs(rc["yes_ratio"] - 0.5) < 0.12
    assert rb["auroc"] == pytest.approx(rc["auroc"])          # threshold control: same AUROC
    assert rc["f1_lo"] <= rc["f1"] <= rc["f1_hi"]
    assert ev.alpha(vcd) in ev.vcd_alphas
    cmp = ev.compare(base, ctrl, subset="random")
    assert cmp["d_auroc"] == pytest.approx(0.0)
    tab = ev.table([base, ctrl], views=("clean", "jpeg@3"), ci=False)
    drop = add_relative_drop(tab)
    assert set(drop.corruption) == {"clean", "jpeg"} and (drop[drop.view == "clean"].f1_rel_drop == 0).all()
    tab2 = pd.concat([tab[tab.method == "baseline"].assign(method=f"lora_s{s}", family="lora") for s in range(3)])
    assert (seed_summary(tab2).n_seeds == 3).all()
