"""M5 raw match statistics against training ground truth (CPU, torch-free; also embedded in the Kaggle script).

Pair classes: SAME (both images in the same non-outlier GT scene), DIFF (different scenes, neither an outlier),
OUTLIER (either image is a GT outlier or unlabelled).
"""
from __future__ import annotations

import numpy as np

from . import cache, matching

SAME, DIFF, OUTLIER = 1, 0, 2
THRESHOLDS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9)


def scene_labels(df, dataset: str, names: list[str]) -> list[str | None]:
    sub = df[df.dataset == dataset]
    m = dict(zip(sub.image.astype(str), sub.scene.astype(str)))
    return [m.get(n) for n in names]


def pair_classes(i: np.ndarray, j: np.ndarray, scenes: list) -> np.ndarray:
    out = np.full(len(i), OUTLIER, np.int8)
    for p, (a, b) in enumerate(zip(i, j)):
        sa, sb = scenes[int(a)], scenes[int(b)]
        if sa is None or sb is None or sa == "outliers" or sb == "outliers":
            continue
        out[p] = SAME if sa == sb else DIFF
    return out


def threshold_grid(covis, count, cls, status, thresholds=THRESHOLDS) -> list[dict]:
    """Per threshold: share of matched pairs rejected, GT same-scene false-reject rate, DIFF/OUTLIER accept rate."""
    ok = status == matching.OK
    rows = []
    for t in thresholds:
        keep = ok & (covis >= t) & (count > 0)
        row = {"threshold": t, "rejected_share": float(1 - keep[ok].mean()) if ok.any() else None}
        for name, c in (("same", SAME), ("diff", DIFF), ("outlier", OUTLIER)):
            sel = ok & (cls == c)
            row[f"{name}_n"] = int(sel.sum())
            row[f"{name}_kept"] = float(keep[sel].mean()) if sel.any() else None
        row["same_false_reject"] = None if row["same_kept"] is None else 1 - row["same_kept"]
        rows.append(row)
    return rows


def covis_hist(covis, cls, status, bins: int = 10) -> dict:
    ok = status == matching.OK
    edges = np.linspace(0, 1, bins + 1)
    return {"edges": edges.tolist(), **{name: np.histogram(covis[ok & (cls == c)], edges)[0].tolist()
                                        for name, c in (("same", SAME), ("diff", DIFF), ("outlier", OUTLIER))}}


def folder_summary(store: dict, cls: np.ndarray) -> dict:
    st, cnt, cv = store["status"], store["count"], store["covis"]
    ok = st == matching.OK

    def q(x):
        return None if not len(x) else {"p10": float(np.percentile(x, 10)), "median": float(np.median(x)), "p90": float(np.percentile(x, 90))}

    return {"pairs": int(len(st)), "ok": int(ok.sum()), "failed": int((st == matching.FAILED).sum()), "missing": int((st == matching.MISSING).sum()),
            "zero_match_share": float((cnt[ok] == 0).mean()) if ok.any() else None, "matches": q(cnt[ok]),
            "matches_same": q(cnt[ok & (cls == SAME)]), "covis_same": q(cv[ok & (cls == SAME)]), "covis_diff": q(cv[ok & (cls == DIFF)]),
            "sec_per_pair": q(store["sec"][ok]), "classes": {"same": int((cls == SAME).sum()), "diff": int((cls == DIFF).sum()), "outlier": int((cls == OUTLIER).sum())}}


def sample_inliers(folder, store: dict, pair_ids, thr_px_per_1024: float = 2.0) -> dict:
    """MAGSAC fundamental-matrix inlier ratio on a sample of pairs (CPU; sampled, never on the hot path)."""
    import cv2

    m = cache.read_manifest(folder)
    kps = {}
    ratios, inl = [], []
    for p in pair_ids:
        lo, hi = store["offset"][p], store["offset"][p + 1]
        idx = store["idx"][lo:hi].astype(np.int64)
        if len(idx) < 8:
            continue
        a, b = int(store["i"][p]), int(store["j"][p])
        for k in (a, b):
            if k not in kps:
                kps[k] = cache.read_keypoint_file(folder, k)[0]
        p0, p1 = kps[a][idx[:, 0]].astype(np.float64), kps[b][idx[:, 1]].astype(np.float64)
        sa, sb = m["sizes"][m["images"][a]], m["sizes"][m["images"][b]]
        thr = thr_px_per_1024 * max(max(sa), max(sb)) / 1024
        cv2.setRNGSeed(0)
        _, mask = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, thr, 0.999, 10000)
        if mask is not None:
            inl.append(int(mask.sum()))
            ratios.append(float(mask.sum() / len(idx)))
    return {"sampled": len(ratios), "median_inliers": float(np.median(inl)) if inl else None,
            "median_ratio": float(np.median(ratios)) if ratios else None}


def compare_arms(main: dict, es: dict, cls: np.ndarray, threshold: float = 0.8) -> dict:
    """Early-stop arm vs the full run on the pairs both finished: time, stop layer, decision agreement, early rejects."""
    both = (main["status"] == matching.OK) & (es["status"] == matching.OK)
    if not both.any():
        return {"pairs": 0}
    dm, de = main["covis"][both] >= threshold, es["covis"][both] >= threshold
    c = cls[both]
    same = c == SAME
    sl = es["stop_layer"][both]
    return {"pairs": int(both.sum()), "median_sec_main": float(np.median(main["sec"][both])), "median_sec_es": float(np.median(es["sec"][both])),
            "time_ratio": float(es["sec"][both].sum() / max(main["sec"][both].sum(), 1e-9)),
            "decision_agreement": float((dm == de).mean()),
            "es_rejects_main_accepts": int((dm & ~de).sum()), "es_accepts_main_rejects": int((~dm & de).sum()),
            "same_pairs": int(same.sum()), "same_early_rejected": int((same & ~de).sum()), "same_rejected_by_full": int((same & ~dm).sum()),
            "stop_layer_counts": {str(k): int(v) for k, v in zip(*np.unique(sl, return_counts=True))},
            "match_count_ratio_median": float(np.median(es["count"][both][dm & de] / np.maximum(main["count"][both][dm & de], 1))) if (dm & de).any() else None}


def pack_globals(handles: dict, out_path) -> int:
    """One npz of every stored global descriptor, keys '<dataset>/<image>' (the format scripts/eval_pairs.py reads)."""
    arrs = {}
    for d, h in handles.items():
        names = h.manifest()["images"]
        for name, g in zip(names, cache.load_globals(h.folder, len(names))):
            if g is not None:
                arrs[f"{d}/{name}"] = g.astype(np.float32)
    np.savez_compressed(out_path, **arrs)
    return len(arrs)
