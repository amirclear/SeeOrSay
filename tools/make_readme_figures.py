"""Figures used in README.md (assets/). Re-run after changing corruption parameters.

    python tools/make_readme_figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallu.corruptions import CORRUPTIONS, PARAMS, SEVERITIES, make_view  # noqa: E402
from hallu.download import COCO_IMG, download  # noqa: E402
from hallu.metrics import auroc, binary_metrics  # noqa: E402

ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PRESENT, ABSENT, TAU = "#257de0", "#f47230", "#191919"  # reference palette slots 1-2
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

# ------------------------------------------------------------------ 1. corruption grid (real POPE image)
NAME = "COCO_val2014_000000233426.jpg"  # POPE: vase, potted plant, dining table
img_path = download(COCO_IMG.format(split="val2014", name=NAME), ROOT / "data/coco/val2014" / NAME)
img = Image.open(img_path).convert("RGB")
w = 320
img = img.resize((w, round(img.height * w / img.width)), Image.LANCZOS)

LABEL = {"gaussian_blur": "Gaussian\nblur", "gaussian_noise": "Gaussian\nnoise", "jpeg": "JPEG\ncompression",
         "occlusion": "Occlusion", "brightness": "Brightness"}
FMT = {"gaussian_blur": "σ = {}", "gaussian_noise": "std = {}", "jpeg": "quality {}",
       "occlusion": "{:.0%} hidden", "brightness": "V + {}"}
rows = list(CORRUPTIONS) + ["vcd"]
fig, axes = plt.subplots(len(rows), 6, figsize=(13, 1.62 * len(rows) + 0.6))
for r, c in enumerate(rows):
    for k in range(6):
        ax = axes[r, k]
        if c == "vcd":
            view = "clean" if k == 0 else f"clean+vcd"
            if k > 1:
                ax.axis("off")
                continue
            title = "clean" if k == 0 else "diffusion noise, t = 500"
        else:
            view = "clean" if k == 0 else f"{c}@{k}"
            title = "clean" if k == 0 else FMT[c].format(PARAMS[c][k - 1])
        ax.imshow(make_view(img, view, NAME))
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=9, color=INK2, pad=3)
        if r == 0 and k:
            ax.text(0.5, 1.32, f"severity {k}", transform=ax.transAxes, ha="center", fontsize=10.5, color=INK,
                    weight="bold")
        if k == 0:
            ax.set_ylabel(LABEL.get(c, "VCD\ncontrast view"), fontsize=11, color=INK, rotation=0, ha="right",
                          va="center", labelpad=14)
fig.tight_layout(h_pad=0.9, w_pad=0.4)
fig.savefig(ASSETS / "corruption_grid.jpg", dpi=110, pil_kwargs={"quality": 88})
plt.close(fig)

# ------------------------------------------------------------------ 2. concept: calibration vs grounding
rng = np.random.default_rng(7)
n = 4000
y = np.r_[np.ones(n), np.zeros(n)].astype(int)
scenarios = [
    ("Baseline", "biased towards 'yes'", rng.normal(np.where(y, 2.2, 0.8), 1.3), 0.0),
    ("Threshold shift only", "same scores, τ moved", None, None),
    ("Better grounding", "classes pulled apart", rng.normal(np.where(y, 2.9, -0.6), 1.3), 0.0),
]
base = scenarios[0][2]
scenarios[1] = ("Threshold shift only", "same scores, τ moved", base, float(np.median(base)))
bins = np.linspace(-5, 7.5, 60)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
top = max(np.histogram(sc[2][y == c], bins)[0].max() for sc in scenarios for c in (0, 1))
for ax, (title, sub, s, tau) in zip(axes, scenarios):
    ax.hist(s[y == 1], bins, color=PRESENT, alpha=0.55, label="object present", edgecolor="white", linewidth=0.4)
    ax.hist(s[y == 0], bins, color=ABSENT, alpha=0.55, label="object absent", edgecolor="white", linewidth=0.4)
    ax.axvline(tau, color=TAU, lw=2, ls="--")
    ax.set_ylim(0, top * 1.35)
    ax.text(tau + 0.15, top * 1.25, f"τ = {tau:.1f}", fontsize=10.5, color=INK, ha="left", weight="bold")
    m = binary_metrics(y, s > tau)
    ax.set_title(f"{title}\n", fontsize=13, color=INK, loc="left")
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK2)
    ax.text(0.98, 0.66, (f"Acc    {m['acc']:.3f}\nF1     {m['f1']:.3f}\n"
                                      f"Yes    {m['yes_ratio']:.0%}\nAUROC  {auroc(y, s):.3f}"),
            transform=ax.transAxes, ha="right", va="top", fontsize=10.5, family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=GRID))
    ax.set_xlabel("Δ = logit(Yes) − logit(No)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.set_yticks([])
axes[0].legend(frameon=False, loc="upper left", fontsize=9.5, bbox_to_anchor=(0, 1.0))
fig.text(0.995, 0.01, "illustrative synthetic data", ha="right", fontsize=8.5, color=INK2, style="italic")
fig.tight_layout()
fig.savefig(ASSETS / "calibration_vs_grounding.png", dpi=130)
plt.close(fig)
print("wrote", *sorted(p.name for p in ASSETS.iterdir()))
