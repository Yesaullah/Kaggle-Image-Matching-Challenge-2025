"""M11 upgrade pass: which pairs get re-matched at 10k keypoints, and how the two stores are merged.

Pure store logic (numpy only); the runner (imc.runner) schedules it. The pair SET always comes from the base (4k) run:
status OK, covisibility >= threshold, at least one match. The upgrade only changes the matches of those pairs.
Keypoints are score-sorted, so base (4k) indices stay valid in the first `n_kp` (10k) cached keypoints (docs/M5.md).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import matching
from .matchset import FolderMatches, PairMatches

RULES = ("weak_image", "matches")

DEFAULTS = {
    "enabled": False,
    "n_kp": 10000,
    "tag": "k10",
    "rule": "weak_image",
    "frac": 1.0,
    "pairs_per_s": 6.0,               # used for admission only; M3 measured 6.85 pairs/s on two T4s
    "est_per_image_s": 10.0,          # remap estimate (admission, pending work) = max(map_floor_s, this * n_images)
    "per_image_s": 20.0,              # remap kill cap = max(map_floor_s, per_image_s * n_images), clipped to map_end
    "map_floor_s": 300.0,
    "est_cheap_s_per_image": 4.0,     # estimate for cheap-pass mapping that is still pending
    "margin_s": 600.0,
    "min_registered_frac": 1.0,       # remap replaces a folder only if it registers >= ceil(frac * current)
    "min_registered_gain": 0,         # ... and >= current + this (1: only when the remap registers strictly more)
}


def kept_pairs(store: dict, min_covisibility: float) -> np.ndarray:
    """Pair indices with status OK, covisibility >= `min_covisibility` and at least one match (ascending)."""
    ok = (store["status"] == matching.OK) & (store["covis"] >= min_covisibility) & (store["count"] >= 1)   # NaN covis: False
    return np.flatnonzero(ok).astype(np.int64)


def image_match_counts(store: dict, pair_ids: np.ndarray) -> np.ndarray:
    """Per image index: total base match count over the given pairs (a pair counts for both of its images)."""
    ids = np.asarray(pair_ids, np.int64)
    i, j = store["i"][ids].astype(np.int64), store["j"][ids].astype(np.int64)
    n = int(max(store["i"].max(), store["j"].max())) + 1 if len(store["i"]) else 0
    out = np.zeros(n, np.int64)
    c = store["count"][ids].astype(np.int64)
    np.add.at(out, i, c)
    np.add.at(out, j, c)
    return out


def rank_pairs(store: dict, pair_ids: np.ndarray, rule: str = "weak_image") -> np.ndarray:
    """`pair_ids` best first, deterministic.

    "weak_image": an image's strength is its total base match count over the given pairs. Pairs are ordered by the
    strength of their weaker image (weakest first), then by their own match count (highest first), then by pair id.
    "matches": highest base match count first, then pair id.
    """
    if rule not in RULES:
        raise ValueError(f"unknown upgrade rule {rule!r}; expected one of {RULES}")
    ids = np.asarray(pair_ids, np.int64).reshape(-1)
    if not len(ids):
        return ids.copy()
    count = store["count"][ids].astype(np.int64)
    if rule == "matches":
        return ids[np.lexsort((ids, -count))]
    strength = image_match_counts(store, ids)
    weak = np.minimum(strength[store["i"][ids]], strength[store["j"][ids]])
    return ids[np.lexsort((ids, -count, weak))]              # lexsort: the last key is the primary one


def select_pairs(folder, base_tag: str = "main", min_covisibility: float = 0.7, frac: float = 1.0,
                 rule: str = "weak_image") -> np.ndarray:
    """Kept base pairs of one folder, ranked, truncated to ceil(frac * number kept). Needs the consolidated base store."""
    store = matching.load_store(folder, base_tag)
    ranked = rank_pairs(store, kept_pairs(store, min_covisibility), rule)
    f = min(1.0, max(0.0, float(frac)))
    return ranked[:int(math.ceil(f * len(ranked) - 1e-9))]


def assemble_upgraded(folder, base_tag: str = "main", up_tag: str = "k10", min_covisibility: float = 0.7,
                      n_kp: int = 10000, min_matches: int = 1) -> FolderMatches:
    """FolderMatches with the base pair set, upgraded matches where available, and the first `n_kp` cached keypoints.

    A pair takes the up-store matches when its up status is OK and it has >= `min_matches` (at least 1) of them, else
    it keeps the base matches. `pair_score` is always the base covisibility. Without an up store: base matches only.
    """
    base = matching.load_store(folder, base_tag)
    if n_kp is not None and int(base["n_cheap"]) > int(n_kp):
        raise ValueError(f"n_kp {n_kp} is smaller than the base n_cheap {int(base['n_cheap'])}: base indices would not fit")
    fm = matching.assemble(folder, base_tag, min_covisibility=min_covisibility, n_kp=n_kp, store=base)
    if not (Path(folder) / f"matches_{up_tag}.npz").is_file():
        return fm
    up = matching.load_store(folder, up_tag)
    if not (np.array_equal(up["i"], base["i"]) and np.array_equal(up["j"], base["j"])):
        raise ValueError(f"store {up_tag!r} does not index the same pair list as {base_tag!r}")
    names = fm.images
    need = max(int(min_matches), 1)
    for p in kept_pairs(base, min_covisibility):
        if up["status"][p] != matching.OK or up["count"][p] < need:
            continue
        a, b = int(base["i"][p]), int(base["j"][p])
        lo, hi = up["offset"][p], up["offset"][p + 1]
        idx, sc = up["idx"][lo:hi].astype(np.uint32), up["score"][lo:hi].astype(np.float32)
        if not names[a] < names[b]:                          # same swap convention as matching.assemble
            a, b, idx = b, a, idx[:, ::-1]
        old = fm.pairs[(names[a], names[b])]
        fm.pairs[(names[a], names[b])] = PairMatches(np.ascontiguousarray(idx), sc, old.pair_score)
    return fm
