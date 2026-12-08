"""M10 loss audit: parallel official scoring, per-dataset diagnostics and counterfactuals (PLAN section 10, E2). docs/M10.md.

Scoring is the official `tools/imc25_utils/metric.py`: `metric.score()` runs unchanged. Its `register_by_Horn` is only
wrapped in a per-job cache, so the diagnostics read the very same registrations without paying the O(n^3) loop twice,
and every diagnosis is checked against the score the metric printed (`self_check`).

Counterfactuals are separate, modified submissions that are re-scored. Their gains are NOT additive.
  drop_wrong        (i)   cluster scene = its majority GT scene; members of other GT scenes and true outliers are removed
  oracle_split      (i-b) every cluster is split by GT scene, poses kept; true outliers are removed
  gt_poses          (ii)  registered members of a scene inside its matched cluster get their GT pose (each scene is only
                          registered against its own images, so GT frames of several scenes may share one cluster)
  fill_unregistered (iii) only unregistered in-scene images get a correct pose (centre mapped into the matched cluster's
                          frame with the inverse Horn similarity) and join that cluster; without a usable cluster they form
                          a new one with GT poses

python -m imc.audit SUBMISSION.csv --datasets ETs stairs --out DIR      (large folders take about 1000 s each)
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import heapq
import io
import json
import os
import sys
import tempfile
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from .score import _LINE, _metric

ROOT = Path(__file__).resolve().parent.parent
OUTLIERS = "outliers"
VARIANTS = ("fill_unregistered", "drop_wrong", "oracle_split", "gt_poses")     # also the scheduling order
SKIP_TOP = 2          # metric defaults: the first two thresholds are not scored
TO_DEC = 3
NAN_R = ";".join(["nan"] * 9)
NAN_T = ";".join(["nan"] * 3)
COLUMNS = ["dataset", "scene", "image", "rotation_matrix", "translation_vector"]

_METRIC = None


# ---------------------------------------------------------------- the official metric, with cached registration

def load_metric():
    """The official metric module (one per process) whose `register_by_Horn` remembers its results."""
    global _METRIC
    if _METRIC is None:
        m = _metric()
        real = m.register_by_Horn
        cache: dict = {}

        def cached(ev_coord, gt_coord, ransac_threshold, inl_cf, strict_cf):
            key = (ev_coord.shape, ev_coord.tobytes(), gt_coord.tobytes(), np.asarray(ransac_threshold).tobytes(), inl_cf, strict_cf)
            if key not in cache:
                cache[key] = real(ev_coord, gt_coord, ransac_threshold, inl_cf, strict_cf)
            return cache[key]

        m.register_by_Horn = cached
        m._horn_cache = cache
        _METRIC = m
    return _METRIC


# ---------------------------------------------------------------- csv helpers

def read_rows(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def by_dataset(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["dataset"], []).append(r)
    return out


def _vec(field: str) -> np.ndarray:
    return np.array([float(x) for x in field.split(";")])


def _fmt(a) -> str:
    return ";".join(repr(float(x)) for x in np.asarray(a, float).reshape(-1))


def _finite(row: dict) -> bool:
    return bool(np.isfinite(_vec(row["rotation_matrix"])).all() and np.isfinite(_vec(row["translation_vector"])).all())


def _outlier(row: dict) -> dict:
    return {**row, "scene": OUTLIERS, "rotation_matrix": NAN_R, "translation_vector": NAN_T}


def align_rows(gt_rows: list[dict], user_rows: list[dict]) -> tuple[list[dict], dict]:
    """Exactly one submission row per GT image (the metric requires it): extra rows are dropped, missing images become
    outliers, of duplicates the last wins (as in the metric's reader). Returns (rows, counts)."""
    have = {r["image"]: r for r in user_rows}
    gt_names = [r["image"] for r in gt_rows]
    rows = [have[n] if n in have else _outlier({"dataset": gt_rows[0]["dataset"], "image": n}) for n in gt_names]
    return rows, {"rows_added": sum(n not in have for n in gt_names), "rows_dropped": len(set(have) - set(gt_names)),
                  "duplicate_rows": len(user_rows) - len(have)}


# ---------------------------------------------------------------- one job: official score + diagnostics

def _official(metric, ds: str, gt_rows, user_rows, thr_rows, tmp: Path) -> tuple[dict, tuple]:
    g, u, t = tmp / "gt.csv", tmp / "user.csv", tmp / "thr.csv"
    write_rows(g, gt_rows, COLUMNS)
    write_rows(u, user_rows, COLUMNS)
    write_rows(t, thr_rows, ["dataset", "scene", "thresholds"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _, per_ds = metric.score(gt_csv=str(g), user_csv=str(u), thresholds_csv=str(t), verbose=True)
    hits = [m for m in (_LINE.match(line.strip()) for line in buf.getvalue().splitlines()) if m and m[1] == ds]
    if len(hits) != 1:
        raise RuntimeError(f"could not parse metric output for {ds}")
    res = {"score": float(per_ds[0][ds]), "mAA": float(hits[0][3]), "clustering": float(hits[0][4])}
    data = (metric.read_csv(str(g))[ds], metric.read_csv(str(u))[ds], metric.tth_from_csv(str(t))[0][ds])
    return res, data


def diagnose(metric, gt: dict, user: dict, ths_by_scene: dict) -> dict:
    """PLAN E2 diagnostics of one dataset. `gt`/`user`: {scene: {image: {R, t, c}}} as the metric reads them.

    The GT scene -> cluster association repeats the metric's own rule: largest overlap, then highest mAA
    (`np.lexsort((-mAA, -overlap))[0]` over all clusters, with -1 for the 'outliers' column)."""
    clusters = list(user)
    label = {img: s for s, imgs in user.items() for img in imgs}

    def registered(img) -> bool:
        s = label[img]
        return s != OUTLIERS and bool(np.isfinite(user[s][img]["c"]).all())

    confusion = {s: {} for s in gt}
    for s, imgs in gt.items():
        for img in imgs:
            confusion[s][label[img]] = confusion[s].get(label[img], 0) + 1

    scenes, sum_cluster, sum_user, sum_gt, hits = {}, 0.0, 0.0, 0.0, 0.0
    n_scenes, n_scored = 0, 0
    for scene, cams in gt.items():
        if scene == OUTLIERS:
            continue
        n_scenes += 1
        ths = ths_by_scene[scene]
        n_scored = len(ths) - SKIP_TOP
        m = len(cams)
        maa = np.full(len(clusters), -1.0)
        overlap = np.full(len(clusters), -1, int)
        models = [None] * len(clusters)
        for j, c in enumerate(clusters):
            if c == OUTLIERS:
                continue
            good = [k for k in cams if k in user[c]]
            u = np.zeros((3, len(good)))
            g = np.zeros((3, len(good)))
            for a, k in enumerate(good):
                u[:, a] = user[c][k]["c"]
                g[:, a] = cams[k]["c"]
            models[j] = metric.register_by_Horn(u, g, np.asarray(ths), 0, -1)
            maa[j] = metric.mAA_on_cameras(models[j]["err"], ths, m, SKIP_TOP, TO_DEC)
            overlap[j] = len(good)
        best = int(np.lexsort((-maa, -overlap))[0])
        pick, model = clusters[best], models[best]
        sum_cluster += float(overlap[best])
        sum_user += float(len(user[pick])) if model is not None else -1.0
        sum_gt += float(m) if model is not None else -1.0
        if model is not None:
            hits += float(sum(max(int((model["err"][:, k] < ths[k]).sum()) - TO_DEC, 0) for k in range(SKIP_TOP, len(ths))))
        matched = pick if model is not None and overlap[best] > 0 else None
        holding = {c: int(overlap[j]) for j, c in enumerate(clusters) if c != OUTLIERS and overlap[j] > 0}
        cdf, align = [], None
        for k in range(SKIP_TOP, len(ths)):
            count = int((model["err"][:, k] < ths[k]).sum()) if matched is not None else 0
            cdf.append({"threshold": float(ths[k]), "count": count, "share": count / m})
        if matched is not None:
            align = {"inliers": [int(x) for x in np.asarray(model["no_inl"]).reshape(-1)[SKIP_TOP:]],
                     "thresholds": [float(x) for x in ths[SKIP_TOP:]],
                     "transforms": [np.asarray(model["transf_matrix"][k]).tolist() for k in range(SKIP_TOP, len(ths))]}
        scenes[scene] = {
            "images": m, "matched": matched, "metric_pick": pick,
            "overlap": int(overlap[best]) if matched is not None else 0,
            "matched_cluster_size": len(user[matched]) if matched is not None else 0,
            "share_in_matched": (int(overlap[best]) / m) if matched is not None else 0.0,
            "clusters_holding": holding, "n_clusters": len(holding),
            "in_outliers": confusion[scene].get(OUTLIERS, 0),
            "registered": sum(registered(i) for i in cams),
            "registered_tp": sum(label[i] == matched and registered(i) for i in cams) if matched is not None else 0,
            "mAA": float(maa[best]) * 100 if matched is not None else 0.0,
            "cdf": cdf, "align": align,
        }

    clustering = 0.0 if sum_user == 0 else sum_cluster / sum_user
    denom = max(0.0, n_scored * (sum_gt - n_scenes * TO_DEC))
    maa_ds = 0.0 if denom == 0 else hits / denom
    outl = list(gt.get(OUTLIERS, {}))
    return {"images": sum(len(v) for v in gt.values()),
            "registered": sum(registered(i) for s in gt.values() for i in s),
            "confusion": confusion, "scenes": scenes,
            "true_outliers": {"n": len(outl), "accepted": sum(label[i] != OUTLIERS for i in outl),
                              "accepted_with_pose": sum(registered(i) for i in outl)},
            "recomputed": {"mAA": maa_ds * 100, "clustering": clustering * 100}}


def run_job(task: dict) -> dict:
    """Worker entry point (picklable). task: dataset, gt, user, thr (row lists) and `diag` (bool). Never raises."""
    t0 = time.time()
    try:
        metric = load_metric()
        metric._horn_cache.clear()
        with tempfile.TemporaryDirectory(prefix="m10_") as td:
            res, (gt, user, ths) = _official(metric, task["dataset"], task["gt"], task["user"], task["thr"], Path(td))
        res["score_s"] = round(time.time() - t0, 2)
        if task.get("diag"):
            d = diagnose(metric, gt, user, ths)
            d["self_check"] = bool(abs(d["recomputed"]["mAA"] - res["mAA"]) <= 0.006
                                   and abs(d["recomputed"]["clustering"] - res["clustering"]) <= 0.006)
            res["diag"] = d
        return res
    except Exception as e:  # noqa: BLE001  one dataset must not take the others down
        return {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:], "score_s": round(time.time() - t0, 2)}
    finally:
        if _METRIC is not None:
            _METRIC._horn_cache.clear()


# ---------------------------------------------------------------- scheduler

def run_jobs(jobs: list, workers: int, on_result, soft_deadline: float | None = None, hard_deadline: float | None = None) -> list:
    """Run (priority, task) jobs, lowest priority first. `on_result(task, result)` may return more (priority, task) jobs.

    No job starts after `soft_deadline`; at `hard_deadline` running workers are killed (both absolute time.time()).
    `workers <= 1` runs in this process. Returns the tasks that never produced a result."""
    heap, seq = [], 0

    def push(items):
        nonlocal seq
        for pr, task in items or []:
            heapq.heappush(heap, (pr, seq, task))
            seq += 1

    def late(limit) -> bool:
        return limit is not None and time.time() >= limit

    push(jobs)
    if workers <= 1:
        while heap and not late(soft_deadline):
            _, _, task = heapq.heappop(heap)
            push(on_result(task, run_job(task)))
        return [t for _, _, t in heap]

    unfinished, running = [], {}
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        while heap or running:
            while heap and len(running) < workers and not late(soft_deadline):
                pr, _, task = heapq.heappop(heap)
                running[pool.submit(run_job, task)] = (pr, task)
            if not running:
                break
            timeout = None if hard_deadline is None else max(0.1, min(30.0, hard_deadline - time.time()))
            done, _ = wait(list(running), timeout=timeout, return_when=FIRST_COMPLETED)
            broken = False
            for f in done:
                pr, task = running.pop(f)
                try:
                    res = f.result()
                except BrokenProcessPool as e:           # a worker died (memory): every running future fails with it
                    broken = True
                    task["_attempts"] = task.get("_attempts", 0) + 1
                    if task["_attempts"] < 2:
                        push([(pr, task)])
                        continue
                    res = {"error": f"worker process died: {e}"}
                push(on_result(task, res))
            if broken:
                for f, (pr, task) in list(running.items()):
                    push([(pr, task)])
                running.clear()
                pool.shutdown(wait=False, cancel_futures=True)
                pool = ProcessPoolExecutor(max_workers=workers)
            if late(hard_deadline):
                unfinished += [t for _, t in running.values()]
                for p in list((getattr(pool, "_processes", None) or {}).values()):
                    p.kill()
                break
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return unfinished + [t for _, _, t in heap]


def default_workers() -> int:
    return max(1, os.cpu_count() or 1)


def score_datasets_parallel(gt_csv, user_csv, thresholds_csv, workers: int | None = None) -> dict:
    """{dataset: {"score", "mAA", "clustering", "score_s"}} (percent) for every dataset present in both files.

    One official-metric job per dataset, largest first. A dataset whose rows are incomplete gets {"error": ...}."""
    gt, user, thr = (by_dataset(read_rows(p)) for p in (gt_csv, user_csv, thresholds_csv))
    order = sorted((d for d in gt if d in user), key=lambda d: (-len(gt[d]), d))
    jobs = [((k,), {"key": d, "dataset": d, "gt": gt[d], "user": user[d], "thr": thr.get(d, [])}) for k, d in enumerate(order)]
    out: dict = {}

    def done(task, res):
        out[task["key"]] = res

    run_jobs(jobs, min(workers or default_workers(), max(1, len(jobs))), done)
    return {d: out[d] for d in order if d in out}


# ---------------------------------------------------------------- counterfactual submissions

def _gt_scene(gt_rows) -> dict:
    return {r["image"]: r["scene"] for r in gt_rows}


def cf_drop_wrong(gt_rows, user_rows, diag=None) -> tuple[list[dict], dict]:
    """(i) A cluster's scene is its majority GT scene (ties: first name). Other members, true outliers included, are removed."""
    scene_of = _gt_scene(gt_rows)
    counts: dict = {}
    for r in user_rows:
        if r["scene"] != OUTLIERS and scene_of[r["image"]] != OUTLIERS:
            c = counts.setdefault(r["scene"], {})
            c[scene_of[r["image"]]] = c.get(scene_of[r["image"]], 0) + 1
    major = {c: min(v, key=lambda s: (-v[s], s)) for c, v in counts.items()}
    rows, wrong, outl = [], 0, 0
    for r in user_rows:
        if r["scene"] != OUTLIERS and scene_of[r["image"]] != major.get(r["scene"]):
            outl += scene_of[r["image"]] == OUTLIERS
            wrong += scene_of[r["image"]] != OUTLIERS
            rows.append(_outlier(r))
        else:
            rows.append(dict(r))
    return rows, {"removed_wrong_scene": wrong, "removed_true_outliers": outl, "cluster_scene": major}


def cf_oracle_split(gt_rows, user_rows, diag=None) -> tuple[list[dict], dict]:
    """(i-b) Split every cluster by GT scene, poses kept. True outliers are removed."""
    scene_of = _gt_scene(gt_rows)
    rows, outl = [], 0
    for r in user_rows:
        s = scene_of[r["image"]]
        if r["scene"] == OUTLIERS:
            rows.append(dict(r))
        elif s == OUTLIERS:
            rows.append(_outlier(r))
            outl += 1
        else:
            rows.append({**r, "scene": f"{r['scene']}__{s}"})
    return rows, {"removed_true_outliers": outl, "clusters_after": len({r["scene"] for r in rows} - {OUTLIERS})}


def cf_gt_poses(gt_rows, user_rows, diag) -> tuple[list[dict], dict]:
    """(ii) Registered members of a scene inside its matched cluster take their GT pose."""
    gt = {r["image"]: r for r in gt_rows}
    matched = {s: v["matched"] for s, v in diag["scenes"].items()}
    rows, replaced, skipped = [], 0, 0
    for r in user_rows:
        g = gt[r["image"]]
        if g["scene"] != OUTLIERS and matched.get(g["scene"]) == r["scene"] and r["scene"] != OUTLIERS and _finite(r):
            if _finite(g):
                rows.append({**r, "rotation_matrix": g["rotation_matrix"], "translation_vector": g["translation_vector"]})
                replaced += 1
                continue
            skipped += 1
        rows.append(dict(r))
    return rows, {"replaced": replaced, "skipped_nonfinite_gt": skipped}


def _usable_similarity(align: dict | None) -> tuple[np.ndarray, float, int] | None:
    """(inverse of the best scored-threshold transform, that threshold, inliers): most inliers, ties to the strictest."""
    if not align:
        return None
    inl = align["inliers"]
    for k in sorted(range(len(inl)), key=lambda k: (-inl[k], align["thresholds"][k])):
        T = np.asarray(align["transforms"][k], float)
        if inl[k] >= 3 and np.isfinite(T).all() and abs(np.linalg.det(T[:3, :3])) > 1e-18:
            return np.linalg.inv(T), align["thresholds"][k], inl[k]
    return None


def cf_fill_unregistered(gt_rows, user_rows, diag) -> tuple[list[dict], dict]:
    """(iii) Only unregistered in-scene images (outliers, or a cluster row without a finite pose) get a correct answer."""
    gt = {r["image"]: r for r in gt_rows}
    plan = {s: (v["matched"], _usable_similarity(v["align"])) for s, v in diag["scenes"].items()}
    rows, per, skipped = [], {}, 0
    for r in user_rows:
        g = gt[r["image"]]
        s = g["scene"]
        if s == OUTLIERS or (r["scene"] != OUTLIERS and _finite(r)):
            rows.append(dict(r))
            continue
        if not _finite(g):
            skipped += 1
            rows.append(dict(r))
            continue
        matched, sim = plan[s]
        R, t = _vec(g["rotation_matrix"]).reshape(3, 3), _vec(g["translation_vector"])
        if sim is not None:
            Tinv, th, inl = sim
            centre = (Tinv @ np.append(-R.T @ t, 1.0))[:3]
            rows.append({**r, "scene": matched, "rotation_matrix": g["rotation_matrix"], "translation_vector": _fmt(-R @ centre)})
            info = per.setdefault(s, {"mode": "matched_cluster", "cluster": matched, "threshold": th, "inliers": inl, "added": 0})
        else:
            name = f"cf3_new_{s}"
            rows.append({**r, "scene": name, "rotation_matrix": g["rotation_matrix"], "translation_vector": g["translation_vector"]})
            info = per.setdefault(s, {"mode": "new_cluster", "cluster": name, "added": 0,
                                      "reason": "no matched cluster" if matched is None else "matched cluster cannot be aligned"})
        info["added"] += 1
    return rows, {"per_scene": per, "added": sum(v["added"] for v in per.values()), "skipped_nonfinite_gt": skipped}


COUNTERFACTUALS = {"drop_wrong": cf_drop_wrong, "oracle_split": cf_oracle_split, "gt_poses": cf_gt_poses,
                   "fill_unregistered": cf_fill_unregistered}


def _signature(rows) -> list:
    """What the metric can see: the partition (labels numbered by first appearance) and the poses."""
    ids: dict = {}
    return [(r["image"], OUTLIERS if r["scene"] == OUTLIERS else ids.setdefault(r["scene"], len(ids)),
             r["rotation_matrix"], r["translation_vector"]) for r in rows]


def _slim(res: dict) -> dict:
    """Variant result: score terms plus the association after the change (the metric may re-match a scene)."""
    d = res.pop("diag", None)
    if d:
        res["self_check"] = d["self_check"]
        res["registered"] = d["registered"]
        res["scenes"] = {s: {k: v[k] for k in ("matched", "overlap", "mAA", "cdf")} for s, v in d["scenes"].items()}
    return res


# ---------------------------------------------------------------- audit

def save_json(obj, path) -> None:
    tmp = str(path) + ".tmp"
    Path(tmp).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def markdown(report: dict) -> str:
    ds = report["datasets"]
    names = {"drop_wrong": "(i) drop wrong", "oracle_split": "(i-b) oracle split", "gt_poses": "(ii) GT poses",
             "fill_unregistered": "(iii) fill unregistered"}
    variants = [v for v in ("drop_wrong", "oracle_split", "gt_poses", "fill_unregistered") if v in report["variants"]]
    lines = ["# M10 loss audit", "",
             "Official metric, percent. Counterfactual cells: score (change from base). Computed separately; do not add them.", "",
             "| dataset | images | registered | score | mAA | clustering | " + " | ".join(names[v] for v in variants) + " |",
             "|---|" + "---|" * (5 + len(variants))]
    cols: dict = {k: [] for k in ["score", *variants]}
    for d in sorted(ds, key=lambda d: ds[d].get("base", {}).get("score", 1e9)):
        b = ds[d].get("base")
        if not b or "score" not in b:
            lines.append(f"| {d} | {ds[d].get('n_images', '')} | | error or not run |" + " |" * (2 + len(variants)))
            continue
        cells, have = [], {"score": b["score"]}
        for v in variants:
            r = ds[d].get("variants", {}).get(v)
            if r and "score" in r:
                have[v] = r["score"]
                cells.append(f"{r['score']:.1f} ({r['score'] - b['score']:+.1f})")
            else:
                cells.append("-")
        if len(have) == len(cols):
            for k, x in have.items():
                cols[k].append(x)
        diag = b.get("diag", {})
        lines.append(f"| {d} | {diag.get('images', '')} | {diag.get('registered', '')} | {b['score']:.2f} | {b['mAA']:.2f} | "
                     f"{b['clustering']:.2f} | " + " | ".join(cells) + " |")
    if cols["score"]:
        base = float(np.mean(cols["score"]))
        cells = [f"{np.mean(cols[v]):.2f} ({np.mean(cols[v]) - base:+.2f})" for v in variants]
        lines.append(f"| mean over {len(cols['score'])} complete | | | {base:.2f} | | | " + " | ".join(cells) + " |")
    lines += ["", "## Per GT scene (base submission)", "",
              "CDF: share of the scene's images whose aligned camera centre is within each scored threshold (strictest first).", "",
              "| dataset | GT scene | images | matched cluster | in matched / cluster size | clusters holding | in outliers | registered TP | mAA | CDF |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for d in sorted(ds):
        for s, v in ds[d].get("base", {}).get("diag", {}).get("scenes", {}).items():
            cdf = " / ".join(f"{100 * c['share']:.0f}" for c in v["cdf"])
            lines.append(f"| {d} | {s} | {v['images']} | {v['matched'] or '-'} | {v['overlap']} / {v['matched_cluster_size']} | "
                         f"{v['n_clusters']} | {v['in_outliers']} | {v['registered_tp']} | {v['mAA']:.1f} | {cdf} |")
    lines += ["", "## True outliers", "", "| dataset | true outliers | accepted into a cluster | accepted with a pose |", "|---|---|---|---|"]
    for d in sorted(ds):
        o = ds[d].get("base", {}).get("diag", {}).get("true_outliers")
        if o:
            lines.append(f"| {d} | {o['n']} | {o['accepted']} | {o['accepted_with_pose']} |")
    bad = [f"{d}/{k}" for d, v in ds.items() for k, r in [("base", v.get("base", {})), *v.get("variants", {}).items()]
           if r.get("error") or r.get("self_check") is False or r.get("diag", {}).get("self_check") is False]
    lines += ["", f"Complete: {report.get('complete')}. Errors or failed self-checks: {', '.join(bad) if bad else 'none'}."]
    if report.get("not_run"):
        lines.append(f"Not run: {', '.join(report['not_run'])}.")
    return "\n".join(lines) + "\n"


def run_audit(gt_csv, user_csv, thresholds_csv, out_dir, workers: int | None = None, soft_deadline: float | None = None,
              hard_deadline: float | None = None, datasets: list[str] | None = None, variants=VARIANTS, meta: dict | None = None) -> dict:
    """Base jobs (largest dataset first), then counterfactuals (weakest dataset first). Saves audit.json / audit.md after
    every result. A counterfactual that leaves the submission unchanged reuses the base score (`unchanged`)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gt, user, thr = (by_dataset(read_rows(p)) for p in (gt_csv, user_csv, thresholds_csv))
    names = sorted((d for d in gt if datasets is None or d in datasets), key=lambda d: (-len(gt[d]), d))
    report = {"meta": meta or {}, "variants": list(variants), "datasets": {}, "complete": False, "not_run": [],
              "missing_from_submission": [d for d in names if d not in user]}
    names = [d for d in names if d in user]
    rows_of: dict = {}
    t0 = time.time()

    def save():
        report["wall_s"] = round(time.time() - t0, 1)
        save_json(report, out / "audit.json")
        (out / "audit.md").write_text(markdown(report), encoding="utf-8")

    jobs = []
    for k, d in enumerate(names):
        rows_of[d], counts = align_rows(gt[d], user[d])
        report["datasets"][d] = {"n_images": len(gt[d]), "rows": counts, "variants": {}}
        jobs.append(((0, 0.0, k), {"key": [d, "base"], "dataset": d, "gt": gt[d], "user": rows_of[d], "thr": thr.get(d, []), "diag": True}))

    def done(task, res):
        d, kind = task["key"]
        entry = report["datasets"][d]
        print(f"[audit {time.time() - t0:7.0f}s] {d} {kind}: {res.get('score', res.get('error'))}", flush=True)
        if kind != "base":
            entry["variants"][kind] = {**entry["variants"].get(kind, {}), **_slim(res)}
            save()
            return []
        entry["base"] = res
        more = []
        if "diag" in res:
            for n, v in enumerate(variants):
                try:
                    rows, info = COUNTERFACTUALS[v](gt[d], rows_of[d], res["diag"])
                    if _signature(rows) == _signature(rows_of[d]):
                        entry["variants"][v] = {**{k: res[k] for k in ("score", "mAA", "clustering")}, "unchanged": True, "info": info}
                        continue
                    entry["variants"][v] = {"info": info}
                    more.append(((1, res["score"], n), {"key": [d, v], "dataset": d, "gt": gt[d], "user": rows, "thr": thr.get(d, []), "diag": True}))
                except Exception as e:  # noqa: BLE001
                    entry["variants"][v] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:]}
        save()
        return more

    save()
    left = run_jobs(jobs, workers or default_workers(), done, soft_deadline, hard_deadline)
    report["not_run"] = [f"{t['key'][0]}/{t['key'][1]}" for t in left]
    report["complete"] = not left and not report["missing_from_submission"] and all(
        "score" in v.get("base", {}) and all("score" in v["variants"].get(x, {}) for x in variants) for v in report["datasets"].values())
    save()
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M10 loss audit of a submission against the training labels.")
    ap.add_argument("submission")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder with train_labels.csv and train_thresholds.csv")
    ap.add_argument("--datasets", nargs="*", help="restrict (large folders take about 1000 s per scoring)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    a = ap.parse_args(argv)
    data = Path(a.data)
    rep = run_audit(data / "train_labels.csv", a.submission, data / "train_thresholds.csv", a.out, a.workers,
                    datasets=a.datasets or None, variants=tuple(a.variants))
    print(markdown(rep))
    return 0 if rep["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
