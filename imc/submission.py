"""Submission helpers: id convention, validator, and CSV writer."""
from __future__ import annotations

import csv
import math
from pathlib import Path

HEADER = ["image_id", "dataset", "scene", "image", "rotation_matrix", "translation_vector"]
NAN_R = ";".join(["nan"] * 9)
NAN_T = ";".join(["nan"] * 3)


def image_id(dataset: str, image: str) -> str:
    """Row id convention seen in sample_submission.csv: '<dataset>_<image>_public'."""
    return f"{dataset}_{image}_public"


def _parse(field: str, n: int) -> list[float] | str:
    """Return floats, or an error string."""
    parts = field.split(";")
    if len(parts) != n:
        return f"expected {n} ';'-separated values, got {len(parts)}"
    try:
        return [float(p) for p in parts]
    except ValueError:
        return "non-numeric value"


def validate_submission(path: str | Path, sample_path: str | Path, max_errors: int = 20) -> list[str]:
    """Return a list of error messages (empty = valid). Checks against the sample's id set."""
    errs: list[str] = []

    def full(msg: str) -> bool:
        errs.append(msg)
        return len(errs) >= max_errors

    with open(sample_path, newline="", encoding="utf-8") as f:
        sample = {r["image_id"]: (r["dataset"], r["image"]) for r in csv.DictReader(f)}

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return ["file is empty"]
        if header != HEADER:
            return [f"bad header {header}; expected {HEADER}"]
        seen: set[str] = set()
        for ln, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != 6:
                if full(f"line {ln}: expected 6 columns, got {len(row)}"):
                    return errs
                continue
            iid, ds, scene, img, rot, tr = row
            if iid in seen and full(f"line {ln}: duplicate image_id {iid}"):
                return errs
            seen.add(iid)
            if iid not in sample:
                if full(f"line {ln}: unknown image_id {iid}"):
                    return errs
                continue
            if sample[iid] != (ds, img) and full(f"line {ln}: dataset/image {(ds, img)} disagree with id {iid}"):
                return errs
            if not scene and full(f"line {ln}: empty scene"):
                return errs
            R, t = _parse(rot, 9), _parse(tr, 3)
            bad = False
            for name, v in (("rotation_matrix", R), ("translation_vector", t)):
                if isinstance(v, str):
                    bad = True
                    if full(f"line {ln}: {name}: {v}"):
                        return errs
            if bad:
                continue
            nan_r = [math.isnan(x) for x in R]
            nan_t = [math.isnan(x) for x in t]
            if any(nan_r) != all(nan_r) or any(nan_t) != all(nan_t) or all(nan_r) != all(nan_t):
                if full(f"line {ln}: pose must be entirely nan (R and t) or entirely finite"):
                    return errs
            elif scene == "outliers" and not all(nan_r) and full(f"line {ln}: 'outliers' rows must have nan pose"):
                return errs
            if any(math.isinf(x) for x in R + t) and full(f"line {ln}: inf value"):
                return errs
    missing = set(sample) - seen
    if missing:
        errs.append(f"{len(missing)} sample ids missing (e.g. {', '.join(sorted(missing)[:3])})")
    return errs


def write_submission(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def rows_from_labels(labels) -> list[dict]:
    """Rows (in label order) that copy the ground truth: a perfect submission for those images.

    `labels` is a DataFrame with train_labels.csv columns. GT 'outliers' rows already carry nan poses.
    """
    return [
        {"image_id": image_id(r.dataset, r.image), "dataset": r.dataset, "scene": r.scene, "image": r.image,
         "rotation_matrix": r.rotation_matrix, "translation_vector": r.translation_vector}
        for r in labels.itertuples()
    ]
