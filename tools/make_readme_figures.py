"""Figures used in README.md (assets/). Re-run after changing corruption parameters.

    python tools/make_readme_figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallu.corruptions import CORRUPTIONS, PARAMS, make_view  # noqa: E402
from hallu.download import COCO_IMG, download  # noqa: E402
from hallu.metrics import auroc, binary_metrics  # noqa: E402

ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

# Plain paper style: Times-like serif text and math, thin black axes, default matplotlib colours.
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "savefig.facecolor": "white",
})
C_PRESENT, C_ABSENT = "#1f77b4", "#ff7f0e"


# ------------------------------------------------------------------ 1. calibration vs grounding
def teaser():
    rng = np.random.default_rng(7)
    n = 4000
    y = np.r_[np.ones(n), np.zeros(n)].astype(int)
    base = rng.normal(np.where(y, 2.2, 0.8), 1.3)
    better = rng.normal(np.where(y, 2.9, -0.6), 1.3)
    panels = [("(a) baseline", base, 0.0),
              ("(b) threshold moved", base, float(np.median(base))),
              ("(c) classes separated", better, 0.0)]
    bins = np.linspace(-5, 7.5, 50)
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.7), sharey=True)
    for ax, (title, s, tau) in zip(axes, panels):
        ax.hist(s[y == 1], bins, histtype="stepfilled", color=C_PRESENT, alpha=0.35, lw=0)
        ax.hist(s[y == 0], bins, histtype="stepfilled", color=C_ABSENT, alpha=0.35, lw=0)
        ax.hist(s[y == 1], bins, histtype="step", color=C_PRESENT, lw=1)
        ax.hist(s[y == 0], bins, histtype="step", color=C_ABSENT, lw=1)
        ax.axvline(tau, color="k", lw=1, ls="--")
        m = binary_metrics(y, s > tau)
        ax.set_title(title, fontsize=12)
        ax.text(0.98, 0.97, f"acc {m['acc']:.2f}\nyes {m['yes_ratio']:.0%}\nAUROC {auroc(y, s):.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=10, linespacing=1.3)
        ax.text(tau + 0.2, 0.97, r"$\tau$", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=13)
        ax.set_xticks([-4, -2, 0, 2, 4, 6])
        ax.set_xlabel(r"$\Delta = \ell_{\mathrm{Yes}} - \ell_{\mathrm{No}}$", labelpad=8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0].text(-2.6, axes[0].get_ylim()[1] * 0.62, "absent", color=C_ABSENT, fontsize=11)
    axes[0].text(3.3, axes[0].get_ylim()[1] * 0.85, "present", color=C_PRESENT, fontsize=11)
    fig.tight_layout(w_pad=2)
    fig.savefig(ASSETS / "calibration_vs_grounding.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ 2. pipeline
def pipeline():
    boxes = [
        ("image view", "clean, 25 corrupted,\nor + VCD noise"),
        ("Qwen3-VL", "prompt variant\nor LoRA weights"),
        (r"$\Delta$ per question", "one forward pass,\ncached on disk"),
        (r"yes iff $s > \tau$", "$s = \\Delta$, or the VCD\ncombination; $\\tau, \\alpha$\nchosen on validation"),
        ("metrics", "F1, yes-ratio\nand AUROC of $s$"),
    ]
    fig, ax = plt.subplots(figsize=(10, 1.9))
    ax.set_xlim(0, 104.5)
    ax.set_ylim(0, 22)
    ax.axis("off")
    w, gap, x = 17.4, 4.0, 0.5
    for i, (head, body) in enumerate(boxes):
        ax.add_patch(Rectangle((x, 2), w, 18, fill=False, lw=0.9, ec="k"))
        ax.text(x + w / 2, 15.6, head, ha="center", va="center", fontsize=12.5, weight="bold")
        ax.text(x + w / 2, 8.2, body, ha="center", va="center", fontsize=10.5, linespacing=1.35)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.6, 11), (x + w + gap - 0.6, 11),
                                         arrowstyle="-|>", mutation_scale=11, lw=0.9, color="k"))
        x += w + gap
    fig.savefig(ASSETS / "pipeline.png", dpi=160, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ------------------------------------------------------------------ 3. corruption grid (real POPE image)
def corruption_grid():
    name = "COCO_val2014_000000233426.jpg"  # POPE: vase, potted plant, dining table
    path = download(COCO_IMG.format(split="val2014", name=name), ROOT / "data/coco/val2014" / name)
    img = Image.open(path).convert("RGB")
    img = img.resize((300, round(img.height * 300 / img.width)), Image.LANCZOS)
    label = {"gaussian_blur": "blur", "gaussian_noise": "noise", "jpeg": "JPEG",
             "occlusion": "occlusion", "brightness": "brightness"}
    fmt = {"gaussian_blur": r"$\sigma={}$", "gaussian_noise": r"$\sigma={}$", "jpeg": "q = {}",
           "occlusion": "{:.0%} covered", "brightness": "+{}"}
    fig, axes = plt.subplots(len(CORRUPTIONS), 6, figsize=(10, 7.4),
                             gridspec_kw=dict(wspace=0.04, hspace=0.28))
    for r, c in enumerate(CORRUPTIONS):
        for k in range(6):
            ax = axes[r, k]
            ax.imshow(make_view(img, "clean" if k == 0 else f"{c}@{k}", name))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if k:
                ax.set_xlabel(fmt[c].format(PARAMS[c][k - 1]), fontsize=9.5, labelpad=2, color="0.3")
            if r == 0:
                ax.set_title("clean" if k == 0 else f"severity {k}", fontsize=11.5)
            if k == 0:
                ax.set_ylabel(label[c], fontsize=11.5, labelpad=6)
    fig.savefig(ASSETS / "corruption_grid.jpg", dpi=120, bbox_inches="tight", pad_inches=0.05,
                pil_kwargs={"quality": 88})
    plt.close(fig)


if __name__ == "__main__":
    teaser()
    pipeline()
    corruption_grid()
    print("wrote", *sorted(p.name for p in ASSETS.iterdir()))
