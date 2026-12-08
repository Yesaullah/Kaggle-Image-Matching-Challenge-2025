"""Pair generation under one global budget (plan D5). Deterministic: stable sorts, index tie-breaks.

Sources: 0 exhaustive, 1 kNN (symmetric union), 2 two-hop reserve. Priority = global-descriptor similarity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EXHAUSTIVE, KNN, TWOHOP = 0, 1, 2


@dataclass
class PairList:
    i: np.ndarray          # (P,) uint32, i < j
    j: np.ndarray          # (P,) uint32
    priority: np.ndarray   # (P,) float32, sorted descending
    source: np.ndarray     # (P,) uint8
    sim: np.ndarray        # (P,) float32

    def __len__(self) -> int:
        return len(self.i)


def _empty() -> PairList:
    return PairList(np.zeros(0, np.uint32), np.zeros(0, np.uint32), np.zeros(0, np.float32),
                    np.zeros(0, np.uint8), np.zeros(0, np.float32))


def _make(sim: np.ndarray, ii: np.ndarray, jj: np.ndarray, src: np.ndarray) -> PairList:
    s = sim[ii, jj].astype(np.float32)
    o = np.lexsort((jj, ii, -s))            # priority desc, then (i, j) asc
    return PairList(ii[o].astype(np.uint32), jj[o].astype(np.uint32), s[o], src[o].astype(np.uint8), s[o])


def exhaustive_pairs(sim: np.ndarray) -> PairList:
    n = len(sim)
    if n < 2:
        return _empty()
    ii, jj = np.triu_indices(n, 1)
    return _make(sim, ii, jj, np.full(len(ii), EXHAUSTIVE))


class _Folder:
    """Per-folder state: similarity and the stable neighbour order, computed once for all k."""

    def __init__(self, sim: np.ndarray, exclude=None):
        s = np.nan_to_num(np.asarray(sim, np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
        keep = np.ones(len(s), bool)
        if exclude is not None and len(exclude):
            keep[np.asarray(list(exclude), np.int64)] = False
        self.idx = np.flatnonzero(keep).astype(np.uint32)      # valid image index -> original index
        s = s[np.ix_(keep, keep)]
        n = len(s)
        self.n, self.sim = n, s
        if n >= 2:
            m = s.copy()
            np.fill_diagonal(m, -np.inf)
            self.order = np.argsort(-m, axis=1, kind="stable")[:, : n - 1]   # excludes self (always last)
        self.cache: dict[int, PairList] = {}

    def knn(self, k: int):
        """Symmetric kNN union at degree k: (i, j, key) with key = i*n + j, i < j."""
        n = self.n
        if n < 2 or n - 1 <= k:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
        if ("knn", k) not in self.cache:
            a = np.repeat(np.arange(n), k)
            b = self.order[:, :k].reshape(-1)
            key = np.unique(np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b))
            self.cache[("knn", k)] = (key // n, key % n, key)
        return self.cache[("knn", k)]

    def knn_count(self, k: int) -> int:
        return self.n * (self.n - 1) // 2 if self.n - 1 <= k else len(self.knn(k)[2])

    def pairs(self, k: int, k_min: int, twohop_frac: float) -> PairList:
        if k not in self.cache:
            pl = self._build(k, k_min, twohop_frac)
            pl.i, pl.j = self.idx[pl.i], self.idx[pl.j]         # back to original indices (order preserved)
            self.cache[k] = pl
        return self.cache[k]

    def count(self, k: int, k_min: int, twohop_frac: float) -> int:
        return len(self.pairs(k, k_min, twohop_frac))

    def _build(self, k: int, k_min: int, twohop_frac: float) -> PairList:
        n, s = self.n, self.sim
        if n < 2:
            return _empty()
        if n - 1 <= k:
            return exhaustive_pairs(s)
        ki, kj, key = self.knn(k)
        src = np.full(len(key), KNN)
        quota = math.ceil(twohop_frac * len(key)) if twohop_frac > 0 else 0
        if quota:
            ti, tj = self._twohop(ki, kj, key, quota, k_min)
            ki, kj = np.concatenate([ki, ti]), np.concatenate([kj, tj])
            src = np.concatenate([src, np.full(len(ti), TWOHOP)])
        return _make(s, ki.astype(np.int64), kj.astype(np.int64), src)

    def _twohop(self, ki, kj, key, quota: int, k_min: int):
        n, s = self.n, self.sim
        deg = np.bincount(np.concatenate([ki, kj]), minlength=n)
        best = np.where(np.eye(n, dtype=bool), -np.inf, s).max(axis=1)
        needy = np.flatnonzero((deg < k_min) | (best <= np.percentile(best, 10)))
        adj = [[] for _ in range(n)]
        for x, y in zip(ki.tolist(), kj.tolist()):
            adj[x].append(y)
            adj[y].append(x)
        adj = [np.array(sorted(v), np.int64) for v in adj]
        ks, vs = [], []
        for i in needy.tolist():
            ms = adj[i]
            if not len(ms):
                continue
            js = np.concatenate([adj[m] for m in ms])
            ms_rep = np.repeat(ms, [len(adj[m]) for m in ms])
            ok = js != i
            js, ms_rep = js[ok], ms_rep[ok]
            vs.append(np.minimum(s[i, ms_rep], s[ms_rep, js]))
            ks.append(np.minimum(i, js).astype(np.int64) * n + np.maximum(i, js))
        if not ks:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        kk, vv = np.concatenate(ks), np.concatenate(vs)
        o = np.lexsort((kk, -vv))                        # best score first, ties by key
        kk, vv = kk[o], vv[o]
        kk, first = np.unique(kk, return_index=True)     # best score per pair
        vv = vv[first]
        keep = ~np.isin(kk, key)
        kk, vv = kk[keep], vv[keep]
        o = np.lexsort((kk, -vv))[:quota]
        kk = kk[o]
        return kk // n, kk % n


def build_pairs(sim: np.ndarray, k: int, k_min: int = 20, twohop_frac: float = 0.1) -> PairList:
    """Pairs for one folder at per-image degree k (exhaustive when n-1 <= k)."""
    return _Folder(sim).pairs(k, k_min, twohop_frac)


def p_max_from_cfg(cfg: dict) -> int:
    """match_budget_s * pairs_per_s * derate; accepts the full config or its `pipeline` section."""
    p = cfg.get("pipeline", cfg)["pairs"]
    return int(p["match_budget_s"] * p["pairs_per_s"] * p["derate"])


def solve_budget(folder_sims: dict[str, np.ndarray], p_max: int, k_min: int = 20,
                 twohop_frac: float = 0.1, exclude: dict | None = None) -> tuple[int, dict[str, PairList], dict]:
    """Largest global k* >= k_min with total pairs <= p_max (overrun at k_min is kept and reported).

    exclude: optional {dataset: image indices} (e.g. failed images) that never appear in any pair;
    exhaustive counts and the n-1 <= k test use only the remaining images.
    """
    exclude = exclude or {}
    fs = {d: _Folder(s, exclude.get(d)) for d, s in folder_sims.items()}

    def total(k: int) -> int:
        if sum(f.knn_count(k) for f in fs.values()) > p_max:     # cheap lower bound, skips the two-hop pass
            return p_max + 1
        return sum(f.count(k, k_min, twohop_frac) for f in fs.values())

    hi_k = max([f.n - 1 for f in fs.values()] + [k_min])
    lo = k_min
    overrun = total(lo) > p_max
    if not overrun:
        hi = hi_k
        while lo < hi:                       # largest k with total(k) <= p_max
            mid = (lo + hi + 1) // 2
            if total(mid) <= p_max:
                lo = mid
            else:
                hi = mid - 1
    pl = {d: f.pairs(lo, k_min, twohop_frac) for d, f in fs.items()}
    info = {"k_star": lo, "p_max": int(p_max), "total": sum(len(v) for v in pl.values()), "overrun": bool(overrun),
            "k_min": k_min, "twohop_frac": twohop_frac,
            "per_folder": {d: int(len(v)) for d, v in pl.items()},
            "exhaustive": sorted(d for d, f in fs.items() if f.n - 1 <= lo)}
    return lo, pl, info
