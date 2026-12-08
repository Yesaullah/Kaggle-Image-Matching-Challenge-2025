"""Split one COLMAP model into several scenes when its 3D tracks say so (poses unchanged).

Image graph: a 3D point seen in L distinct images adds 1/(L-1) to every image pair that sees it. For k = 2..max_k,
normalized spectral clustering proposes k groups. A proposal is valid if every group has >= min_child images and
<= max_escape of its weighted degree leaves the group. The largest valid k wins; no valid k keeps the model whole.
Calibrated on the saved diag maps (build/m15/cut_probe.py): vineyard (3 merged scenes) k=3 max escape 0.014,
amy (one scene) best k=2 max escape 0.025, haiper (two cross-linked scenes) >= 0.25.
"""
from __future__ import annotations

import numpy as np

DEFAULTS = {"enabled": False, "min_child": 12, "max_k": 4, "max_escape": 0.015}


def track_graph(rec, names: list[str]) -> np.ndarray:
    """Weighted image graph over `names` (registered images of `rec`)."""
    index = {n: i for i, n in enumerate(names)}
    id_index = {iid: index[rec.images[iid].name] for iid in rec.reg_image_ids() if rec.images[iid].name in index}
    g = np.zeros((len(names), len(names)))
    for _, p in rec.points3D.items():
        ids = {id_index[el.image_id] for el in p.track.elements if el.image_id in id_index}
        if len(ids) > 1:
            ix = np.fromiter(ids, int)
            g[np.ix_(ix, ix)] += 1.0 / (len(ids) - 1)
    np.fill_diagonal(g, 0)
    return g


def propose(g: np.ndarray, cfg: dict) -> tuple[np.ndarray | None, dict]:
    """(labels or None, info). Images without track links join the largest group."""
    from sklearn.cluster import KMeans

    min_child, max_k, max_esc = int(cfg["min_child"]), int(cfg["max_k"]), float(cfg["max_escape"])
    n = len(g)
    info: dict = {"n": n, "tried": []}
    if n < 2 * min_child:
        info["reason"] = "small"
        return None, info
    deg = g.sum(1)
    ok = deg > 0
    G, d = g[np.ix_(ok, ok)], deg[ok]
    if len(d) < 2 * min_child:
        info["reason"] = "few linked"
        return None, info
    _, vecs = np.linalg.eigh(G / np.sqrt(d[:, None] * d[None, :]))
    best = None
    for k in range(2, max_k + 1):
        if len(d) < k * min_child:
            break
        x = vecs[:, -k:]
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        lab = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(x)
        sizes = np.bincount(lab, minlength=k)
        esc = [float(G[np.ix_(lab == c, lab != c)].sum() / d[lab == c].sum()) for c in range(k)]
        valid = bool(sizes.min() >= min_child and max(esc) <= max_esc)
        info["tried"].append({"k": k, "sizes": sizes.tolist(), "max_escape": round(max(esc), 4), "valid": valid})
        if valid:
            best = lab
    if best is None:
        info["reason"] = "no valid k"
        return None, info
    full = np.full(n, int(np.bincount(best).argmax()))
    full[ok] = best
    info["k"] = int(best.max() + 1)
    return full, info


def split_model(rec, model: dict, cfg: dict) -> tuple[list[dict], dict]:
    """`model` = {name: pose} of `rec`. Returns ([model] or its children, info)."""
    names = list(model)
    try:
        lab, info = propose(track_graph(rec, names), {**DEFAULTS, **cfg})
    except Exception as e:  # noqa: BLE001  (splitting is optional: any failure keeps the model whole)
        return [model], {"n": len(names), "error": f"{type(e).__name__}: {e}"}
    if lab is None:
        return [model], info
    kids = [{n: model[n] for n, c in zip(names, lab) if c == k} for k in range(int(lab.max()) + 1)]
    return [m for m in kids if m], info
