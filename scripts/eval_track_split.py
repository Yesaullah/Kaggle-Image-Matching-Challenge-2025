"""Score a fixed 3D-track partition on the four saved exhaustive diagnostic maps.

Run from the project root with Python, NumPy, pandas and scikit-learn installed.
The scorer and training labels are used only after generating the predictions.
"""
import argparse
import csv
import sqlite3
import struct
import tempfile
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from imc.score import score_subset

DIAG = ROOT / "build/m8/kaggle_diag"
MIN_SIZE = 6
MAX_ESCAPE = 0.05


def read_track_graph(points_file, names_by_id, image_index):
    graph = np.zeros((len(image_index), len(image_index)))
    with points_file.open("rb") as stream:
        n_points, = struct.unpack("<Q", stream.read(8))
        for _ in range(n_points):
            stream.read(43)  # point ID, XYZ, RGB, reprojection error
            n_obs, = struct.unpack("<Q", stream.read(8))
            observations = np.frombuffer(stream.read(8 * n_obs), dtype="<i4").reshape(-1, 2)
            names = {names_by_id[int(i)] for i in observations[:, 0]}
            indices = [image_index[name] for name in names if name in image_index]
            if len(indices) > 1:
                graph[np.ix_(indices, indices)] += 1 / (len(names) - 1)
    np.fill_diagonal(graph, 0)
    return graph


def partition(graph):
    degrees = graph.sum(axis=1)
    if np.any(degrees == 0) or len(degrees) < 2 * MIN_SIZE:
        return None, "insufficient supported views"
    affinity = graph / np.sqrt(degrees[:, None] * degrees[None, :])
    values, vectors = np.linalg.eigh(affinity)
    values = values[::-1]
    max_parts = min(6, len(degrees) // MIN_SIZE)
    n_parts = 1 + int(np.argmax(values[:max_parts] - values[1:max_parts + 1]))
    if n_parts == 1:
        return None, "largest gap at one"
    coords = vectors[:, -n_parts:]
    coords = coords / np.maximum(np.linalg.norm(coords, axis=1, keepdims=True), 1e-12)
    parts = KMeans(n_clusters=n_parts, n_init=20, random_state=0).fit_predict(coords)
    sizes = np.bincount(parts, minlength=n_parts)
    escapes = []
    for part in range(n_parts):
        inside = parts == part
        escapes.append(graph[np.ix_(inside, ~inside)].sum() / degrees[inside].sum())
    detail = f"k={n_parts} sizes={sizes.tolist()} max_escape={max(escapes):.4f}"
    if min(sizes) < MIN_SIZE or max(escapes) > MAX_ESCAPE:
        return None, detail
    return parts, detail


def split_predictions(rows, diag):
    changed = set()
    by_dataset = {}
    for row in rows:
        if row["scene"] != "outliers":
            groups = by_dataset.setdefault(row["dataset"], {})
            groups.setdefault(row["scene"], []).append(row)
    for dataset, groups in sorted(by_dataset.items()):
        run = diag / "diag/work" / f"work_{dataset}" / "run"
        if not (run / "colmap.db").exists():
            continue
        with sqlite3.connect((run / "colmap.db").resolve().as_uri() + "?mode=ro", uri=True) as db:
            names_by_id = dict(db.execute("SELECT image_id, name FROM images"))
        points_files = sorted((run / "sparse").glob("*/points3D.bin"))
        for cluster, members in sorted(groups.items()):
            if len(members) < 2 * MIN_SIZE:
                continue
            index = {row["image"]: i for i, row in enumerate(members)}
            # Match the submitted cluster to the model supporting most of its members.
            best_graph = None
            best_support = (0, 0.0)
            for file in points_files:
                graph = read_track_graph(file, names_by_id, index)
                degrees = graph.sum(axis=1)
                support = (np.count_nonzero(degrees), degrees.sum())
                if support > best_support:
                    best_graph, best_support = graph, support
            if best_graph is None:
                continue
            parts, detail = partition(best_graph)
            print(dataset, cluster, len(members), "split" if parts is not None else "keep", detail, flush=True)
            if parts is not None:
                changed.add(dataset)
                for row, part in zip(members, parts):
                    row["scene"] = f"{cluster}_track{part}"
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true", help="Run the official scorer on changed folders")
    args = parser.parse_args()
    with (DIAG / "submission.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with threadpool_limits(limits=1):
        changed = split_predictions(rows, DIAG)
    with (ROOT / "data/train_labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = {(r["dataset"], r["image"]): r["scene"] for r in csv.DictReader(stream)}
    for dataset in sorted(changed):
        subset = [r for r in rows if r["dataset"] == dataset]
        gt = [labels[(dataset, r["image"])] for r in subset]
        pred = [r["scene"] for r in subset]
        print(dataset, "ARI on all folder rows", adjusted_rand_score(gt, pred), dict(Counter(pred)), flush=True)
    if args.score and changed:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "prediction.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(score_subset(csv_path, sorted(changed)).to_string(index=False))


if __name__ == "__main__":
    main()
