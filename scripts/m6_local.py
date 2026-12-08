"""Run the M6 stage (COLMAP bridge on the real M5 matches) locally on CPU: no Kaggle time, no GPU quota.

Needs build/m5/postrun/m5_out/{matches,pairs,manifest,kp}_<dataset>.* (fetched from imc-m5-match) and data/train images.
  python scripts/m6_local.py [--min-covis 0.5] [--folders ETs,stairs] [--per-folder-s 1200] [--out build/m6/local]
Writes <out>/submission_train.csv, <out>/m6_results.json, then score with imc.score.score_subset (printed at the end).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from imc import m6_stage  # noqa: E402


class Handle:
    def __init__(self, folder: Path):
        self.folder = folder

    def manifest(self) -> dict:
        return json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))


def unpack(src: Path, dst: Path, data: Path, folders: list[str] | None) -> dict:
    handles = {}
    for mf in sorted(src.glob("manifest_*.json")):
        d = mf.stem[len("manifest_"):]
        if folders and d not in folders:
            continue
        f = dst / d
        (f / "kp").mkdir(parents=True, exist_ok=True)
        m = json.loads(mf.read_text(encoding="utf-8"))
        m["image_dir"] = str(data / "train" / d)
        (f / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        shutil.copyfile(src / f"matches_{d}.npz", f / "matches_main.npz")
        shutil.copyfile(src / f"pairs_{d}.npz", f / "pairs.npz")
        with np.load(src / f"kp_{d}.npz") as z:
            for i in range(len(m["images"])):
                kp = z[f"kp{i}"].astype(np.float32)
                np.savez(f / "kp" / f"{i:05d}.npz", kp=kp, scores=np.zeros(len(kp), np.float32))
        handles[d] = Handle(f)
    return handles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="build/m5/postrun/m5_out")
    ap.add_argument("--out", default="build/m6/local")
    ap.add_argument("--min-covis", type=float, default=0.5)
    ap.add_argument("--folders")
    ap.add_argument("--per-folder-s", type=float, default=1200.0)
    ap.add_argument("--total-s", type=float, default=6 * 3600)
    a = ap.parse_args()
    from imc.config import load_config

    cfg = load_config("configs/default.yaml")
    out = ROOT / a.out
    handles = unpack(ROOT / a.src, out / "cache", ROOT / "data", a.folders.split(",") if a.folders else None)
    res = m6_stage.run_stage(handles, cfg["colmap"], out, a.min_covis, time.time() + a.total_s, a.per_folder_s)
    (out / "m6_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    from imc.score import score_subset

    import pandas as pd
    sub = pd.read_csv(res["csv"], dtype=str, keep_default_na=False)
    print(score_subset(res["csv"], sorted(sub.dataset.unique())).round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
