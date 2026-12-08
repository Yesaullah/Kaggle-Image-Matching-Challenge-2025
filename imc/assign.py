"""Models -> scene clusters -> submission rows. Reuses imc.submission (no duplicate format code)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from imc.submission import NAN_R, NAN_T, image_id

Pose = tuple[np.ndarray, np.ndarray]          # (R 3x3 world->camera, t 3)
Model = dict[str, Pose]                        # image name -> pose


def models_to_assignment(models: list[Model], min_model_size: int = 3) -> dict[str, tuple[str, Pose]]:
    """Each model is a cluster. An image in several models goes to the largest one (the overlap-primary
    association rule, docs/M1.md). Models left with fewer than `min_model_size` images are dropped and their
    images become outliers (absent from the result). Clusters are named cluster0.. by descending size."""
    order = sorted(range(len(models)), key=lambda i: (-len(models[i]), i))
    owner: dict[str, int] = {}
    for i in order:
        for name in models[i]:
            owner.setdefault(name, i)
    members: dict[int, list[str]] = {}
    for name, i in owner.items():
        members.setdefault(i, []).append(name)
    kept = [i for i in sorted(members, key=lambda i: (-len(members[i]), i)) if len(members[i]) >= min_model_size]
    out: dict[str, tuple[str, Pose]] = {}
    for k, i in enumerate(kept):
        for name in members[i]:
            out[name] = (f"cluster{k}", models[i][name])
    return out


def _fmt(a, fmt="{:.9f}") -> str:
    return ";".join(fmt.format(float(x)) for x in np.asarray(a, float).reshape(-1))


def sample_rows(dataset: str, sample_path: str | Path) -> list[dict]:
    with open(sample_path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["dataset"] == dataset]


def rows_for_dataset(sample: list[dict], assignment: dict[str, tuple[str, Pose]]) -> list[dict]:
    """One row per SAMPLE row (not per database image); image_id/dataset/image are copied from the sample.
    Images without a result get scene 'outliers' and nan pose."""
    rows = []
    for r in sample:
        hit = assignment.get(r["image"])
        if hit is None:
            scene, R, t = "outliers", NAN_R, NAN_T
        else:
            scene, (Rm, tv) = hit
            R, t = _fmt(Rm), _fmt(tv)
        rows.append({"image_id": r["image_id"] if r.get("image_id") else image_id(r["dataset"], r["image"]),
                     "dataset": r["dataset"], "scene": scene, "image": r["image"],
                     "rotation_matrix": R, "translation_vector": t})
    return rows
