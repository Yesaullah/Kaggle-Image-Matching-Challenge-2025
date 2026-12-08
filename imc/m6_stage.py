"""Guarded M6 stage for the Kaggle bundle: real FlexGlue matches -> COLMAP bridge -> train-format submission rows.

Runs after the M5 outputs are packed, never raises, and every folder goes through `run_in_subprocess` (hard kill), so it
cannot damage the M5 results. It is a first, UNTUNED look: it measures verification/mapper wall time at real scale and gives
a first train score (computed offline from the CSV with the official metric). Folders are processed smallest first until the
time cap is reached; folders not reached become all-outlier rows.
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

from . import colmap_bridge as cb
from . import matching
from .assign import models_to_assignment, rows_for_dataset
from .log import get_logger
from .submission import write_submission

log = get_logger(__name__)


def run_stage(handles: dict, colmap_cfg: dict, out_dir, min_covisibility: float, cap_abs_time: float,
              per_folder_s: float = 1200.0, tag: str = "main") -> dict:
    """Returns {"folders": {dataset: {...}}, "csv": path, "min_covisibility": ...}. Never raises for a folder."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    min_size = cb.default_cfg(colmap_cfg)["mapper"]["min_model_size"]
    order = sorted(handles, key=lambda d: (len(handles[d].manifest()["images"]), d))
    folders, rows = {}, []
    for d in order:
        h = handles[d]
        names = h.manifest()["images"]
        sample = [{"dataset": d, "image": n, "image_id": ""} for n in names]
        asg, info = {}, {"images": len(names), "min_covisibility": min_covisibility}
        remaining = cap_abs_time - time.time()
        if remaining < 90:
            info["status"] = "skipped_time"
        else:
            t0 = time.time()
            try:
                fm = matching.assemble(h.folder, tag, min_covisibility=min_covisibility)
                info["pairs_kept"] = len(fm.pairs)
                info["matches_kept"] = int(sum(len(p.idx) for p in fm.pairs.values()))
                res = cb.run_in_subprocess(fm, colmap_cfg, out_dir / f"work_{d}", min(per_folder_s, remaining - 30))
                asg = models_to_assignment(res.models, min_size)
                info.update(status=res.status, message=res.message[-300:], stats=res.stats,
                            models=sorted((len(m) for m in res.models), reverse=True), registered=len(asg))
            except Exception as e:  # noqa: BLE001  one bad folder must not stop the stage
                info.update(status="stage_error", message=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:])
            info["wall_s"] = round(time.time() - t0, 1)
        folders[d] = info
        rows += rows_for_dataset(sample, asg)
        log.info("m6 %s: %s", d, {k: v for k, v in info.items() if k not in ("traceback", "stats")})
    csv_path = out_dir / "submission_train.csv"
    write_submission(rows, csv_path)
    return {"folders": folders, "csv": str(csv_path), "min_covisibility": min_covisibility, "order": order}
