"""Load YAML settings from ``configs/``."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
DATA = ROOT / "data"
RUNS = ROOT / "runs"


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict[str, Any]:
    """Read ``configs/<name>`` (cached)."""
    with open(CONFIG_DIR / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def physics() -> dict[str, Any]:
    """The physics/design-space settings (``configs/physics.yaml``)."""
    return load_yaml("physics.yaml")
