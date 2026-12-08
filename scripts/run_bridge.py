"""End to end: SIFT stand-in -> COLMAP bridge -> submission rows -> validate -> score against the training labels.

    python scripts/run_bridge.py --datasets ETs imc2023_theather_imc2024_church --tag sift [--inproc] [--deadline 3000]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from imc import colmap_bridge as cb  # noqa: E402
from imc.assign import models_to_assignment, rows_for_dataset, sample_rows  # noqa: E402
from imc.config import load_config  # noqa: E402
from imc.score import score_subset  # noqa: E402
from imc.submission import validate_submission, write_submission  # noqa: E402
import sift_standin  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--tag", default="sift")
    ap.add_argument("--inproc", action="store_true", help="run the mapper in this process (no kill guard)")
    ap.add_argument("--deadline", type=float, default=None, help="seconds per folder (subprocess kill)")
    a = ap.parse_args(argv)
    cfg = load_config("configs/default.yaml").get("colmap", {})
    sample = ROOT / "data" / "sample_submission.csv"
    out_dir = ROOT / "build" / "m6"
    all_rows = {}
    for ds in a.datasets:
        fm = sift_standin.build(ds)
        work = out_dir / f"work_{ds}"
        t0 = time.time()
        res = (cb.run_folder(fm, cfg, work, a.deadline) if a.inproc
               else cb.run_in_subprocess(fm, cfg, work, a.deadline))
        asg = models_to_assignment(res.models, cb.default_cfg(cfg)["mapper"]["min_model_size"])
        all_rows[ds] = rows_for_dataset(sample_rows(ds, sample), asg)
        sizes = sorted((len(m) for m in res.models), reverse=True)
        print(f"{ds}: status={res.status} models={sizes} registered_in_clusters={len(asg)}/{len(fm.images)} "
              f"wall={time.time() - t0:.0f}s stats={res.stats} {res.message}")
    full = pd.read_csv(sample, dtype=str, keep_default_na=False)
    rows = []
    for ds in full.dataset.unique():
        rows += all_rows.get(ds) or rows_for_dataset(sample_rows(ds, sample), {})
    csv_path = out_dir / f"submission_{a.tag}.csv"
    write_submission(rows, csv_path)
    errs = validate_submission(csv_path, sample)
    print("validate_submission:", "OK" if not errs else errs[:5])
    df = score_subset(csv_path, a.datasets)
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False))
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
