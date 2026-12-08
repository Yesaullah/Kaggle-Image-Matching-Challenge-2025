"""Folder and image discovery from sample_submission.csv, plus image reading.

Images are sorted by name; an image's index in that order is its stable ID, so pair keys (i, j)
with i < j match the `a < b` rule of imc.matchset.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from .log import get_logger

log = get_logger(__name__)


@dataclass
class FolderSpec:
    dataset: str
    image_dir: Path
    images: list[str]
    sizes: dict[str, tuple[int, int]] = field(default_factory=dict)   # name -> (width, height); (0, 0) if unreadable


def read_rgb(path: str | Path) -> np.ndarray:
    """Decode to a contiguous uint8 (H, W, 3) RGB array in stored pixel order (EXIF ignored).

    Grayscale, alpha and 16-bit files are converted to 8-bit RGB. Raises IOError if unreadable.
    """
    p = Path(path)
    try:
        buf = np.fromfile(p, np.uint8)          # fromfile + imdecode also handles non-ASCII Windows paths
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if buf.size else None
    except OSError as e:
        raise IOError(f"cannot read image {p}: {e}") from e
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise IOError(f"cannot decode image {p}")
    return np.ascontiguousarray(bgr[:, :, ::-1])


def image_size(path: str | Path) -> tuple[int, int]:
    """(width, height) from the file header, stored pixel order (no EXIF transpose)."""
    with Image.open(path) as im:
        return im.size


def discover_folders(sample_csv: str | Path, image_root: str | Path, read_sizes: bool = True) -> dict[str, FolderSpec]:
    """Folders from sample_submission.csv (columns dataset, image); files live in <image_root>/<dataset>/."""
    df = pd.read_csv(sample_csv, usecols=["dataset", "image"])
    root = Path(image_root)
    specs: dict[str, FolderSpec] = {}
    for ds, g in df.groupby("dataset", sort=True):
        names = sorted(set(g["image"].astype(str)))
        spec = FolderSpec(str(ds), root / str(ds), names)
        if read_sizes:
            for n in names:
                try:
                    spec.sizes[n] = image_size(spec.image_dir / n)
                except Exception as e:  # unreadable file: keep going, extraction marks it failed
                    log.warning("size unreadable for %s/%s: %s", ds, n, e)
                    spec.sizes[n] = (0, 0)
        specs[str(ds)] = spec
    return specs
