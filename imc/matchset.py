"""Data contract between the matching engine (M5) and the COLMAP bridge (M6).

An in-memory protocol, not a file format. Keypoints are full canonical float32 arrays in
ORIGINAL-resolution pixels, COLMAP corner convention (top-left pixel centre = 0.5, 0.5).
Pair keys are (a, b) with a < b (by file name); `idx` indexes keypoints[a], keypoints[b].
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class PairMatches:
    idx: np.ndarray                       # (M, 2) uint32
    score: np.ndarray | None = None       # (M,) float32, optional per-match confidence
    pair_score: float | None = None       # optional pair-level score (e.g. covisibility)


@dataclass
class FolderMatches:
    dataset: str
    image_dir: Path
    images: list[str]
    keypoints: dict[str, np.ndarray]
    pairs: dict[tuple[str, str], PairMatches] = field(default_factory=dict)
    image_sizes: dict[str, tuple[int, int]] | None = None   # name -> (width, height), optional bounds check


def validate(fm: FolderMatches) -> None:
    """Raise ValueError on any contract violation. Runs before any COLMAP call."""
    if len(set(fm.images)) != len(fm.images):
        raise ValueError("duplicate image names")
    d = Path(fm.image_dir)
    if not d.is_dir():
        raise ValueError(f"image_dir {d} is not a directory")
    names = set(fm.images)
    for n in fm.images:
        if not (d / n).is_file():
            raise ValueError(f"image file missing: {d / n}")
        kp = fm.keypoints.get(n)
        if kp is None:
            raise ValueError(f"no keypoints for {n}")
        if kp.dtype != np.float32 or kp.ndim != 2 or kp.shape[1] != 2:
            raise ValueError(f"keypoints[{n}] must be float32 (N,2), got {kp.dtype} {kp.shape}")
        if not np.isfinite(kp).all():
            raise ValueError(f"keypoints[{n}] has non-finite values")
        if fm.image_sizes and n in fm.image_sizes:
            w, h = fm.image_sizes[n]
            if len(kp) and (kp.min() < 0 or kp[:, 0].max() > w or kp[:, 1].max() > h):
                raise ValueError(f"keypoints[{n}] outside the {w}x{h} image")
    for (a, b), pm in fm.pairs.items():
        if a not in names or b not in names:
            raise ValueError(f"pair ({a},{b}) references an unknown image")
        if not a < b:
            raise ValueError(f"pair key ({a},{b}) must satisfy a < b")
        idx = np.asarray(pm.idx)
        if idx.ndim != 2 or idx.shape[1] != 2 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(f"pair ({a},{b}): idx must be integer (M,2)")
        if len(idx):
            if idx.min() < 0 or idx[:, 0].max() >= len(fm.keypoints[a]) or idx[:, 1].max() >= len(fm.keypoints[b]):
                raise ValueError(f"pair ({a},{b}): index out of bounds")
        if pm.score is not None and len(pm.score) != len(idx):
            raise ValueError(f"pair ({a},{b}): score length mismatch")


def save_npz(fm: FolderMatches, path: str | Path) -> None:
    """Internal handoff to the mapping subprocess (M5 need not use it)."""
    arrays: dict[str, np.ndarray] = {}
    meta = {"dataset": fm.dataset, "image_dir": str(fm.image_dir), "images": fm.images,
            "image_sizes": fm.image_sizes, "pairs": []}
    for i, n in enumerate(fm.images):
        arrays[f"kp{i}"] = fm.keypoints[n]
    for j, ((a, b), pm) in enumerate(fm.pairs.items()):
        arrays[f"idx{j}"] = np.asarray(pm.idx, np.uint32)
        has = pm.score is not None
        if has:
            arrays[f"sc{j}"] = np.asarray(pm.score, np.float32)
        meta["pairs"].append([a, b, has, pm.pair_score])
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez(path, **arrays)


def load_npz(path: str | Path) -> FolderMatches:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(bytes(z["meta"]).decode())
    kps = {n: z[f"kp{i}"] for i, n in enumerate(meta["images"])}
    pairs = {}
    for j, (a, b, has, ps) in enumerate(meta["pairs"]):
        pairs[(a, b)] = PairMatches(z[f"idx{j}"], z[f"sc{j}"] if has else None, ps)
    sizes = meta["image_sizes"]
    if sizes:
        sizes = {k: tuple(v) for k, v in sizes.items()}
    return FolderMatches(meta["dataset"], Path(meta["image_dir"]), meta["images"], kps, pairs, sizes)
