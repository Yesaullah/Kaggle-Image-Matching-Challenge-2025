"""Local scorer: wraps the official tools/imc25_utils/metric.py.

metric.score() returns only per-dataset score; mAA and clustering are printed when verbose=True,
so we capture and parse that output. metric.py ignores the image_id column (it reads columns by name).
Warning: its Horn registration loops over camera triplets in pure Python (O(n^3) per scene pair),
so large scenes (100+ posed images) are slow.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_LINE = re.compile(r"^(\S+): score=([\d.]+)% \(mAA=([\d.]+)%, clusterness=([\d.]+)%\)$")


def _metric():
    spec = importlib.util.spec_from_file_location("imc25_metric", ROOT / "tools" / "imc25_utils" / "metric.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_files(gt_csv: str | Path, user_csv: str | Path, thresholds_csv: str | Path) -> pd.DataFrame:
    """Per-dataset table (score, mAA, clustering, all 0-100) plus a final 'MEAN' row."""
    metric = _metric()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        (final, _, _), per_ds = metric.score(
            gt_csv=str(gt_csv), user_csv=str(user_csv), thresholds_csv=str(thresholds_csv), verbose=True
        )
    rows = []
    for line in buf.getvalue().splitlines():
        m = _LINE.match(line.strip())
        if m:
            rows.append((m[1], float(m[2]), float(m[3]), float(m[4])))
    df = pd.DataFrame(rows, columns=["dataset", "score", "mAA", "clustering"])
    # Sanity: parsed per-dataset scores must match the returned ones.
    for ds, sc in per_ds[0].items():
        parsed = df.loc[df.dataset == ds, "score"]
        if len(parsed) != 1 or abs(parsed.iloc[0] - sc) > 0.01:
            raise RuntimeError(f"could not parse metric output for {ds}")
    df.loc[len(df)] = ["MEAN", float(final), df.mAA.mean(), df.clustering.mean()]
    return df


def score_subset(user_csv: str | Path, datasets: list[str] | None = None, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Score a submission against the training labels, restricted to `datasets` (default: all).

    The submission is filtered to those datasets too (metric.py needs exactly the GT images).
    """
    data_dir = Path(data_dir) if data_dir else ROOT / "data"
    labels = pd.read_csv(data_dir / "train_labels.csv", dtype=str, keep_default_na=False)
    thr = pd.read_csv(data_dir / "train_thresholds.csv", dtype=str, keep_default_na=False)
    sub = pd.read_csv(user_csv, dtype=str, keep_default_na=False)
    if datasets:
        labels, thr, sub = (x[x.dataset.isin(datasets)] for x in (labels, thr, sub))
    with tempfile.TemporaryDirectory() as td:
        g, t, u = Path(td) / "gt.csv", Path(td) / "thr.csv", Path(td) / "user.csv"
        labels.to_csv(g, index=False)
        thr.to_csv(t, index=False)
        sub.to_csv(u, index=False)
        return score_files(g, u, t)


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Score a submission CSV against the training labels.")
    ap.add_argument("submission")
    ap.add_argument("--datasets", nargs="*", help="restrict to these dataset folders (default: all; slow for big ones)")
    a = ap.parse_args(argv)
    df = score_subset(a.submission, a.datasets)
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
