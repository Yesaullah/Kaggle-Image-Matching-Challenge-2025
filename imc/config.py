"""YAML config loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dict. Relative paths resolve against the project root.

    Raises FileNotFoundError if missing, ValueError if the top level is not a mapping.
    """
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{p}: top level must be a mapping, got {type(cfg).__name__}")
    return cfg
