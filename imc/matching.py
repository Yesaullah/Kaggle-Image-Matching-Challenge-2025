"""M5 matching engine: FlexGlue sparse matching over the M4 pair list, shards, store, assembly.

Design (see docs/M5.md):
  * The main run records, it does not filter: `min_covisibility` stays 0, so every pair keeps its covisibility score
    and its per-match scores. The covisibility threshold and a higher per-match score threshold are applied later,
    in `assemble`. (FlexGlue's own `filter_threshold` is baked in at match time; a post-filter can only RAISE it.)
  * One direction per pair (sparse matching is swap-symmetric, M3). Keypoints are the first `n_cheap` of the cached
    score-sorted keypoints, so indices stay valid for the full 10k arrays (the M11 upgrade pass).
  * Work is cut into small chunks (default 64 pairs), best priority first, so a stopped run keeps the best pairs.
    A chunk writes one shard atomically (`<folder>/match/<tag>/<key>.npz`); a missing shard means "not done".
  * `consolidate` merges the shards of a folder into one `matches_<tag>.npz` store.
Torch is imported lazily; tests use `StubBackend`.
"""
from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import cache
from .log import get_logger
from .matchset import FolderMatches, PairMatches
from .workers import Chunk, WorkerPool

log = get_logger(__name__)

MISSING, OK, FAILED = 0, 1, 2          # per-pair status in the store
IDX_DTYPE = np.uint16                  # indices into the n_cheap prefix
STORE_VERSION = 1


# ---------------------------------------------------------------- shards and store

def shard_dir(folder, tag: str) -> Path:
    return Path(folder) / "match" / tag


def shard_path(folder, tag: str, key: str) -> Path:
    return shard_dir(folder, tag) / f"{key}.npz"


def write_shard(folder, tag: str, key: str, recs: list[dict]) -> None:
    """recs: dicts pair, status, idx (M,2), score (M,), covis, stop_layer, sec. One atomic file."""
    counts = np.array([len(r["idx"]) for r in recs], np.int64)
    idx = [np.asarray(r["idx"]).reshape(-1, 2) for r in recs]
    sc = [np.asarray(r["score"]).reshape(-1) for r in recs]
    arrays = {
        "pair": np.array([r["pair"] for r in recs], np.int64),
        "status": np.array([r["status"] for r in recs], np.uint8),
        "count": counts,
        "covis": np.array([r["covis"] for r in recs], np.float32),
        "stop_layer": np.array([r["stop_layer"] for r in recs], np.int16),
        "sec": np.array([r["sec"] for r in recs], np.float32),
        "idx": np.concatenate(idx).astype(IDX_DTYPE) if idx else np.zeros((0, 2), IDX_DTYPE),
        "score": np.concatenate(sc).astype(np.float16) if sc else np.zeros(0, np.float16),
    }
    cache._atomic(shard_path(folder, tag, key), lambda f: np.savez(f, **arrays))


def shard_done(folder, tag: str, key: str) -> bool:
    return shard_path(folder, tag, key).is_file()


def consolidate(folder, tag: str = "main", n_pairs: int | None = None, n_cheap: int | None = None) -> Path:
    """Merge all shards of (folder, tag) into `matches_<tag>.npz`, indexed by position in the saved PairList."""
    folder = Path(folder)
    pl = cache.load_pairs(folder)
    n_pairs = len(pl) if n_pairs is None else n_pairs
    status = np.zeros(n_pairs, np.uint8)
    covis = np.full(n_pairs, np.nan, np.float32)
    stop = np.full(n_pairs, -1, np.int16)
    sec = np.zeros(n_pairs, np.float32)
    count = np.zeros(n_pairs, np.int64)
    parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for f in sorted(shard_dir(folder, tag).glob("*.npz")):
        with np.load(f) as z:
            off = 0
            for k, p in enumerate(z["pair"]):
                c = int(z["count"][k])
                status[p], covis[p], stop[p], sec[p], count[p] = z["status"][k], z["covis"][k], z["stop_layer"][k], z["sec"][k], c
                parts[int(p)] = (z["idx"][off:off + c], z["score"][off:off + c])
                off += c
    empty = (np.zeros((0, 2), IDX_DTYPE), np.zeros(0, np.float16))
    idx = np.concatenate([parts.get(p, empty)[0] for p in range(n_pairs)]) if n_pairs else np.zeros((0, 2), IDX_DTYPE)
    score = np.concatenate([parts.get(p, empty)[1] for p in range(n_pairs)]) if n_pairs else np.zeros(0, np.float16)
    out = folder / f"matches_{tag}.npz"
    cache._atomic(out, lambda f: np.savez(f, version=STORE_VERSION, n_cheap=-1 if n_cheap is None else n_cheap,
                                          i=pl.i, j=pl.j, status=status, covis=covis, stop_layer=stop, sec=sec,
                                          count=count, idx=idx, score=score))
    return out


def load_store(folder, tag: str = "main") -> dict:
    with np.load(Path(folder) / f"matches_{tag}.npz") as z:
        s = {k: z[k] for k in z.files}
    s["offset"] = np.concatenate([[0], np.cumsum(s["count"])]).astype(np.int64)
    return s


def assemble(folder, tag: str = "main", min_covisibility: float = 0.0, min_matches: int = 1,
             min_score: float | None = None, n_kp: int | None = None, store: dict | None = None) -> FolderMatches:
    """FolderMatches for M6 from the store, applying the post-filters.

    Pair kept when status OK, covisibility >= min_covisibility and at least `min_matches` matches survive the optional
    per-match `min_score` (only a raise of FlexGlue's own filter_threshold has an effect). Keypoints are the first `n_kp`
    cached keypoints (default: the n_cheap prefix the matcher used); indices are valid for any n_kp >= n_cheap.
    """
    s = store or load_store(folder, tag)
    n_cheap = int(s["n_cheap"])
    fm = cache.to_folder_matches(folder, n_kp if n_kp is not None else (n_cheap if n_cheap > 0 else None))
    names = fm.images
    for p in range(len(s["i"])):
        if s["status"][p] != OK or not s["covis"][p] >= min_covisibility:
            continue
        a, b = int(s["i"][p]), int(s["j"][p])
        lo, hi = s["offset"][p], s["offset"][p + 1]
        idx, sc = s["idx"][lo:hi].astype(np.uint32), s["score"][lo:hi].astype(np.float32)
        if min_score is not None:
            keep = sc >= min_score
            idx, sc = idx[keep], sc[keep]
        if len(idx) < max(min_matches, 1):
            continue
        if not names[a] < names[b]:                      # PairList guarantees i < j and names are sorted; be safe
            a, b, idx = b, a, idx[:, ::-1]
        fm.pairs[(names[a], names[b])] = PairMatches(np.ascontiguousarray(idx), sc, float(s["covis"][p]))
    return fm


# ---------------------------------------------------------------- backends

class StubBackend:
    """Torch-free backend for tests: matches are a deterministic function of the two keypoint arrays."""

    def __init__(self, max_matches: int = 30, delay: float = 0.0):
        self.max_matches, self.delay = int(max_matches), float(delay)

    def fingerprint(self) -> dict:
        return {"name": "stub", "max_matches": self.max_matches}

    def load(self, folder, i: int, n_cheap: int):
        return cache.read_keypoint_file(folder, i)[0][:n_cheap]

    def match(self, f0, f1) -> dict:
        if self.delay:
            time.sleep(self.delay)
        n = min(len(f0), len(f1), self.max_matches)
        if n == 0:
            return {"idx": np.zeros((0, 2), np.int64), "score": np.zeros(0, np.float32), "covis": 0.0, "stop_layer": 0}
        seed = int(hashlib.sha1(np.ascontiguousarray(f0[:4]).tobytes() + np.ascontiguousarray(f1[:4]).tobytes()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        a = np.sort(rng.choice(len(f0), n, replace=False))
        b = rng.choice(len(f1), n, replace=False)
        return {"idx": np.stack([a, b], 1), "score": rng.random(n).astype(np.float32), "covis": float(rng.random()), "stop_layer": 8}


class FlexGlueBackend:
    """FlexGlue sparse matching from cached descriptor maps and keypoints (fp16 model, one direction per pair)."""

    def __init__(self, weights_path, device: str = "cuda", mp: str = "float16", match_conf: dict | None = None,
                 flexglue_kw: dict | None = None):
        from . import features as F

        self.F = F
        torch = F._torch()
        self.torch = torch
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        F._setup_determinism(self.device)
        self.weights_path = Path(weights_path)
        self.matcher = F.load_flexglue(self.weights_path, self.device, mp, **(flexglue_kw or {}))
        self.match_conf = dict(match_conf or {})
        self._sizes: dict[str, dict] = {}

    def fingerprint(self) -> dict:
        F = self.F
        return {"name": "flexglue", "flexglue_sha256": F.cached_sha256(self.weights_path), "match_conf": self.match_conf,
                "flexglue_version": F.dist_version("flexglue"), "torch_version": F.dist_version("torch")}

    def _size(self, folder, i: int):
        key = str(folder)
        if key not in self._sizes:
            m = cache.read_manifest(folder)
            self._sizes[key] = {"images": m["images"], "sizes": m["sizes"]}
        d = self._sizes[key]
        w, h = d["sizes"][d["images"][i]]
        return self.torch.tensor([[float(w), float(h)]], dtype=self.torch.float32, device=self.device)

    def load(self, folder, i: int, n_cheap: int) -> dict:
        torch, F = self.torch, self.F
        kp = cache.read_keypoint_file(folder, i)[0][:n_cheap]
        return {"features": F.from_storage(cache.load_descriptor(folder, i, mmap=False), self.device),
                "image_size": self._size(folder, i),
                "keypoints": torch.from_numpy(np.ascontiguousarray(kp, np.float32))[None].to(self.device)}

    def match(self, f0, f1) -> dict:
        F = self.F
        with self.torch.inference_mode():
            pred = F.safe_match(self.matcher, f0, f1, **self.match_conf)
            m = F.match_set(pred)
            sc = pred["matching_scores0"][0].float().cpu().numpy()[m[:, 0]] if len(m) else np.zeros(0, np.float32)
            stop = pred.get("stop_layer", -1)
            stop = int(stop.reshape(-1)[0]) if hasattr(stop, "reshape") else int(stop)
            return {"idx": m, "score": sc, "covis": float(pred["covisibility_score"].reshape(-1)[0]), "stop_layer": stop}


def make_engine(backend: str = "flexglue", n_cheap: int = 4096, tag: str = "main", feat_cache: int = 48, **kw) -> "PairEngine":
    """Worker-side factory (picklable dotted path 'imc.matching:make_engine')."""
    if n_cheap > np.iinfo(IDX_DTYPE).max:
        raise ValueError("n_cheap does not fit the uint16 index store")
    be = {"flexglue": FlexGlueBackend, "stub": StubBackend}[backend](**kw)
    return PairEngine(be, n_cheap, tag, feat_cache)


class PairEngine:
    """Runs chunks of pairs against a backend; the WorkerPool calls `run_chunk` in the worker process."""

    def __init__(self, backend, n_cheap: int = 4096, tag: str = "main", feat_cache: int = 48):
        self.backend, self.n_cheap, self.tag = backend, int(n_cheap), tag
        self._lru: OrderedDict = OrderedDict()
        self._cap = int(feat_cache)

    def fingerprint_inputs(self) -> dict:
        return {"role": "match", "n_cheap": self.n_cheap, **self.backend.fingerprint()}

    def _get(self, folder, i: int):
        k = (str(folder), i)
        if k in self._lru:
            self._lru.move_to_end(k)
            return self._lru[k]
        v = self.backend.load(folder, i, self.n_cheap)
        self._lru[k] = v
        while len(self._lru) > self._cap:
            self._lru.popitem(last=False)
        return v

    def run_chunk(self, folder, image_dir, items: list, key: str) -> list:
        """items: [(pair_index, i, j)]. Writes the shard, returns [(pair, status, n_matches, seconds)]."""
        recs, summary = [], []
        for p, i, j in items:
            t0 = time.perf_counter()
            try:
                out = self.backend.match(self._get(folder, i), self._get(folder, j))
                idx = np.asarray(out["idx"]).reshape(-1, 2)
                rec = {"pair": p, "status": OK, "idx": idx, "score": np.asarray(out["score"], np.float32),
                       "covis": float(out["covis"]), "stop_layer": int(out["stop_layer"])}
            except Exception as e:                                   # a bad pair must not lose the chunk
                log.warning("pair %d (%d,%d) failed: %s: %s", p, i, j, type(e).__name__, e)
                rec = {"pair": p, "status": FAILED, "idx": np.zeros((0, 2), IDX_DTYPE), "score": np.zeros(0, np.float32),
                       "covis": float("nan"), "stop_layer": -1}
            rec["sec"] = time.perf_counter() - t0
            recs.append(rec)
            summary.append((p, rec["status"], len(rec["idx"]), rec["sec"]))
        write_shard(folder, self.tag, key, recs)
        return summary


# ---------------------------------------------------------------- parent side

class MatchJob:
    """WorkerPool job for pair chunks. Items are (pair_index, i, j); done = the chunk's shard exists."""

    def __init__(self, tag: str = "main"):
        self.tag = tag

    def remaining(self, ch: Chunk) -> list:
        return [] if shard_done(ch.folder, self.tag, ch.key) else list(ch.items)

    def record(self, results: dict, ch: Chunk, res) -> None:
        results[(ch.dataset, ch.key)] = res

    def recovered(self, results: dict, ch: Chunk, remaining: list) -> None:
        if not remaining:
            results[(ch.dataset, ch.key)] = "recovered"

    def single(self, ch: Chunk, item, task_id: int) -> Chunk:
        return Chunk(ch.dataset, ch.folder, ch.image_dir, [item], 1, task_id, key=f"p{item[0]:07d}")

    def give_up(self, results: dict, ch: Chunk, remaining: list) -> None:
        for p, i, j in remaining:
            log.error("pair %d (%d,%d) marked failed after a second worker death", p, i, j)
        write_shard(ch.folder, self.tag, ch.key, [
            {"pair": p, "status": FAILED, "idx": np.zeros((0, 2), IDX_DTYPE), "score": np.zeros(0, np.float32),
             "covis": float("nan"), "stop_layer": -1, "sec": 0.0} for p, _i, _j in remaining])
        results[(ch.dataset, ch.key)] = "failed"


def plan_chunks(handles: dict, tag: str = "main", chunk_pairs: int = 64, subset: dict | None = None,
                order: str = "priority") -> tuple[list[Chunk], int]:
    """Chunks over every folder's saved pair list, best priority first; skips chunks whose shard exists.

    `order="folder"`: smallest folder (by image count) first, then priority within the folder, so each folder's shards
    complete one after the other (lets the M7 runner start mapping early). Default "priority" is unchanged.

    `subset` optionally restricts to {dataset: array of pair indices} (early-stop A/B). Returns (chunks, n_pairs_total).
    `order="given"` keeps the chunks in the order of `subset` (datasets in `handles` order): the M11 upgrade pass ranks
    its own pairs, so a stopped run keeps the best of that ranking.
    """
    ranked, total = [], 0
    for d, h in handles.items():
        pl = cache.load_pairs(h.folder)
        ids = np.arange(len(pl)) if subset is None else np.asarray(subset.get(d, []), np.int64)
        total += len(ids)
        for a in range(0, len(ids), chunk_pairs):
            part = ids[a:a + chunk_pairs]
            key = f"c{int(part[0]):07d}"
            if shard_done(h.folder, tag, key):
                continue
            items = [(int(p), int(pl.i[p]), int(pl.j[p])) for p in part]
            ranked.append((-float(pl.priority[part[0]]), d, int(part[0]), Chunk(d, str(h.folder), "", items, key=key)))
    if order == "folder":
        size = {d: len(handles[d].manifest()["images"]) for d in handles}
        ranked.sort(key=lambda r: (size[r[1]], r[1], r[0], r[2]))
    elif order == "priority":
        ranked.sort(key=lambda r: r[:3])                # best priority first, deterministic ties
    elif order != "given":                              # "given": already in subset order
        raise ValueError(f"unknown chunk order {order!r}")
    return [r[3] for r in ranked], total


def match_all(handles: dict, cfg: dict, backend_kwargs: dict | None = None, backend: str = "flexglue", tag: str = "main",
              devices: list | None = None, stop_event=None, subset: dict | None = None,
              engine_factory: str = "imc.matching:make_engine") -> dict:
    """Match every pair of every folder, write shards, consolidate one store per folder. Returns a summary dict.

    Resumable: chunks with an existing shard are skipped. If `stop_event` fires, pending chunks are dropped and the
    stores contain what was finished (status MISSING for the rest).
    """
    pc = cfg.get("pipeline", cfg)
    chunk_pairs = int(pc.get("workers", {}).get("chunk_pairs", 64))
    n_cheap = int(pc.get("n_cheap", 4096))
    chunks, total = plan_chunks(handles, tag, chunk_pairs, subset)
    t0 = time.time()
    results, stopped = {}, False
    if chunks:
        kw = {"backend": backend, "n_cheap": n_cheap, "tag": tag, **(backend_kwargs or {})}
        with WorkerPool(engine_factory, kw, devices) as pool:
            pool.start()
            results, stopped = pool.extract(chunks, stop_event, MatchJob(tag))
    stores = {d: str(consolidate(h.folder, tag, n_cheap=n_cheap)) for d, h in handles.items()}
    return {"tag": tag, "pairs_total": total, "chunks_run": len(chunks), "stopped": stopped,
            "wall_s": time.time() - t0, "stores": stores}
