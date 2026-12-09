"""Download helpers: RePOPE/POPE annotations, the 500 POPE images, COCO annotations, train2014 images."""
from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm.auto import tqdm

log = logging.getLogger(__name__)

REPOPE_RAW = "https://raw.githubusercontent.com/YanNeu/RePOPE/main/annotations/{}"
ANNOTATION_FILES = [f"coco_{src}_{sub}.json" for src in ("pope", "repope")
                    for sub in ("random", "popular", "adversarial")]
COCO_IMG = "http://images.cocodataset.org/{split}/{name}"
COCO_ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"


def download(url: str, dest: Path, retries: int = 3) -> Path:
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-download"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            log.warning("download %s failed (%d/%d): %s", url, attempt + 1, retries, e)
    raise RuntimeError(f"could not download {url}")


def fetch_pope_annotations(dest_dir: Path) -> None:
    for name in ANNOTATION_FILES:
        download(REPOPE_RAW.format(name), Path(dest_dir) / name)


def fetch_coco_images(names, split: str, dest_dir: Path, workers: int = 16) -> None:
    """split: 'val2014' or 'train2014'. Original COCO JPEGs (no re-encoding)."""
    dest_dir = Path(dest_dir)
    todo = [n for n in sorted(set(names)) if not (dest_dir / n).exists()]
    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(lambda n: download(COCO_IMG.format(split=split, name=n), dest_dir / n), todo),
                  total=len(todo), desc=f"COCO {split}"))


def fetch_coco_annotations(dest_dir: Path) -> None:
    dest_dir = Path(dest_dir)
    want = ["annotations/instances_train2014.json", "annotations/instances_val2014.json"]
    if all((dest_dir / Path(w).name).exists() for w in want):
        return
    zpath = download(COCO_ANN_ZIP, dest_dir / "annotations_trainval2014.zip")
    with zipfile.ZipFile(zpath) as z:
        for w in want:
            with z.open(w) as src, open(dest_dir / Path(w).name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    zpath.unlink()
