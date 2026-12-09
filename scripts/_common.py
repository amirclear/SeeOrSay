"""Make `src/` importable when scripts are run without `pip install -e .`."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def cfg_path(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
