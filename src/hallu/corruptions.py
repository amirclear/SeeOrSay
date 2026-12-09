"""Image corruptions (5 types x 5 severities) and the VCD distortion.

A *view* is a string naming how the image is transformed before it is shown to the model:
    "clean", "gaussian_blur@3", "jpeg@5", ...      and the same with a "+vcd" suffix,
    e.g. "jpeg@2+vcd" = VCD diffusion noise applied on top of JPEG severity 2.
All randomness is seeded from (image name, view), so every run sees identical pixels.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

from .utils import stable_seed

CORRUPTIONS = ("gaussian_blur", "gaussian_noise", "jpeg", "occlusion", "brightness")
SEVERITIES = (1, 2, 3, 4, 5)

# Parameters follow ImageNet-C (Hendrycks & Dietterich, 2019) where it defines the corruption.
PARAMS = {
    "gaussian_blur": (1, 2, 3, 4, 6),             # sigma in pixels
    "gaussian_noise": (0.08, 0.12, 0.18, 0.26, 0.38),  # std on [0, 1] scale
    "jpeg": (25, 18, 15, 10, 7),                  # JPEG quality
    "occlusion": (0.05, 0.10, 0.20, 0.30, 0.40),  # fraction of the image area hidden (target)
    "brightness": (0.1, 0.2, 0.3, 0.4, 0.5),      # added to HSV value channel
}


def _to_float(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def _to_img(x: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))


def gaussian_blur(img, sigma, rng=None):
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=sigma))


def gaussian_noise(img, std, rng):
    x = _to_float(img)
    return _to_img(x + rng.normal(0.0, std, size=x.shape).astype(np.float32))


def jpeg(img, quality, rng=None):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def occlusion(img, frac, rng, n_patches: int = 4, fill: int = 128):
    """Grey rectangles. NOTE: may hide the queried object, so a 'yes' label can become wrong;
    this is reported in the error analysis rather than corrected."""
    x = np.array(img.convert("RGB"))
    h, w = x.shape[:2]
    area = frac * h * w / n_patches
    for _ in range(n_patches):
        aspect = rng.uniform(0.5, 2.0)
        ph = int(min(h, max(1, round(np.sqrt(area / aspect)))))
        pw = int(min(w, max(1, round(np.sqrt(area * aspect)))))
        y0 = rng.integers(0, h - ph + 1)
        x0 = rng.integers(0, w - pw + 1)
        x[y0 : y0 + ph, x0 : x0 + pw] = fill
    return Image.fromarray(x)


def brightness(img, c, rng=None):
    hsv = np.asarray(img.convert("RGB").convert("HSV"), dtype=np.float32) / 255.0
    hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
    return Image.fromarray((hsv * 255 + 0.5).astype(np.uint8), mode="HSV").convert("RGB")


_FUNCS = {
    "gaussian_blur": gaussian_blur,
    "gaussian_noise": gaussian_noise,
    "jpeg": jpeg,
    "occlusion": occlusion,
    "brightness": brightness,
}


def apply_corruption(img: Image.Image, name: str, severity: int, seed: int = 0) -> Image.Image:
    if name not in _FUNCS:
        raise ValueError(f"unknown corruption {name!r}")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be in {SEVERITIES}")
    rng = np.random.default_rng(seed)
    return _FUNCS[name](img, PARAMS[name][severity - 1], rng)


def vcd_noise(img: Image.Image, step: int = 500, total_steps: int = 1000, seed: int = 0) -> Image.Image:
    """Forward-diffusion noise q(x_t | x_0) with a linear beta schedule, as in VCD (Leng et al., 2024).

    VCD adds the noise to the normalised tensor; here it is added in [-1, 1] pixel space and the
    result is quantised back to uint8 so the model's own preprocessing is unchanged.
    """
    betas = np.linspace(1e-4, 0.02, total_steps)
    abar = float(np.cumprod(1.0 - betas)[step - 1])
    x = _to_float(img) * 2.0 - 1.0
    eps = np.random.default_rng(seed).standard_normal(x.shape).astype(np.float32)
    xt = np.sqrt(abar) * x + np.sqrt(1.0 - abar) * eps
    return _to_img((xt + 1.0) / 2.0)


# --------------------------------------------------------------------------- views
def parse_view(view: str):
    """'jpeg@2+vcd' -> ('jpeg', 2, True); 'clean' -> (None, None, False)."""
    vcd = view.endswith("+vcd")
    base = view[: -len("+vcd")] if vcd else view
    if base == "clean":
        return None, None, vcd
    name, sev = base.split("@")
    return name, int(sev), vcd


def make_view(img: Image.Image, view: str, image_name: str, vcd_step: int = 500) -> Image.Image:
    name, sev, vcd = parse_view(view)
    out = img.convert("RGB")
    if name is not None:
        out = apply_corruption(out, name, sev, seed=stable_seed(image_name, name, sev))
    if vcd:
        out = vcd_noise(out, step=vcd_step, seed=stable_seed(image_name, "vcd", view))
    return out


def corruption_views(corruptions=CORRUPTIONS, severities=SEVERITIES) -> list[str]:
    return [f"{c}@{s}" for c in corruptions for s in severities]


def with_vcd(views) -> list[str]:
    return [v + "+vcd" for v in views]
