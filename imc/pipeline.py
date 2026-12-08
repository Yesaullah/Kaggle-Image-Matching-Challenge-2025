"""M4 orchestration: extract every folder (resumable), then solve the global pair budget and save pairs."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import cache
from .folders import FolderSpec
from .log import get_logger
from .matchset import FolderMatches
from .pairs import PairList, p_max_from_cfg, solve_budget
from .retrieval import cosine_sim, gem_pool
from .workers import Chunk, WorkerPool

log = get_logger(__name__)


@dataclass
class FolderHandle:
    dataset: str
    folder: Path

    def manifest(self) -> dict:
        return cache.read_manifest(self.folder)

    def to_folder_matches(self, n: int | None = None) -> FolderMatches:
        return cache.to_folder_matches(self.folder, n)

    def load_pairs(self) -> PairList:
        return cache.load_pairs(self.folder)

    def load_keypoints(self, n: int | None = None) -> dict[str, np.ndarray]:
        return cache.load_keypoints(self.folder, n)

    def load_descriptors(self, idx):
        return cache.load_descriptors(self.folder, idx)


def _global_matrix(folder: Path, n: int, gem_p: float) -> np.ndarray:
    """(n, D) global descriptors: stored `glob` files, else GeM of the descriptor maps, else zeros."""
    gl = cache.load_globals(folder, n)
    if all(g is None for g in gl):
        for i in range(n):
            if (folder / "desc" / f"{i:05d}.npy").is_file():
                gl[i] = gem_pool(np.array(cache.load_descriptor(folder, i)), gem_p)
    dim = next((len(g) for g in gl if g is not None), 1)
    return np.stack([g if g is not None else np.zeros(dim, np.float32) for g in gl]) if n else np.zeros((0, dim), np.float32)


def prepare_all(specs: dict[str, FolderSpec], cfg: dict, extractor_factory: str, extractor_kwargs: dict | None = None,
                devices: list | None = None, stop_event=None, cache_root: str | Path | None = None) -> dict[str, FolderHandle]:
    """Extract all folders, write manifests, solve the pair budget, save pairs. Returns {dataset: FolderHandle}.

    If stop_event fires, extraction ends early and only folders that are fully extracted are returned
    (without pairs); a later call resumes from the cache.
    """
    pc = cfg.get("pipeline", cfg)
    root = Path(cache_root or pc.get("cache_root", "build/cache"))
    chunk_n = int(pc.get("workers", {}).get("chunk_images", 8))
    gem_p = float(pc.get("global", {}).get("gem_p", 3))
    pp = pc["pairs"]
    t_start = time.time()
    with WorkerPool(extractor_factory, extractor_kwargs, devices) as pool:
        inputs = pool.start()
        fp = cache.fingerprint(inputs)
        folders = {d: cache.folder_dir(root, d, fp) for d in specs}
        chunks = []
        for d, spec in specs.items():
            todo = [(i, n) for i, n in enumerate(spec.images) if not cache.is_done(folders[d], i)]
            folders[d].mkdir(parents=True, exist_ok=True)
            for a in range(0, len(todo), chunk_n):
                chunks.append(Chunk(d, str(folders[d]), str(spec.image_dir), todo[a:a + chunk_n]))
        results, stopped = pool.extract(chunks, stop_event)
    t_extract = time.time() - t_start

    handles: dict[str, FolderHandle] = {}
    for d, spec in specs.items():
        f, n = folders[d], len(spec.images)
        if not all((f / "kp" / f"{i:05d}.npz").is_file() for i in range(n)):
            continue                                    # stopped before this folder finished
        counts, status = [], []
        for i in range(n):
            kp, _, failed = cache.read_keypoint_file(f, i)
            counts.append(len(kp))
            status.append("failed" if failed else "ok")
        secs = [r[2] for (dd, _), r in results.items() if dd == d and r[0] == "ok"]
        cache.write_manifest(f, {"dataset": d, "image_dir": str(spec.image_dir), "images": spec.images,
                                 "sizes": {k: list(v) for k, v in spec.sizes.items()}, "n_keypoints": counts,
                                 "status": status, "fingerprint": fp, "extractor": inputs,
                                 "timings": {"extract_s_per_image_mean": float(np.mean(secs)) if secs else 0.0}})
        handles[d] = FolderHandle(d, f)
    if stopped:
        log.warning("stopped early: %d of %d folders extracted", len(handles), len(specs))
        return handles

    sims = {d: cosine_sim(_global_matrix(h.folder, len(specs[d].images), gem_p)) for d, h in handles.items()}
    bad = {d: [i for i, s in enumerate(h.manifest()["status"]) if s == "failed"] for d, h in handles.items()}
    k_star, plist, info = solve_budget(sims, p_max_from_cfg(cfg), int(pp["k_min"]), float(pp["twohop_frac"]), bad)
    info["extract_s"] = t_extract
    if info["overrun"]:
        log.warning("pair budget overrun at k_min: %d pairs > %d", info["total"], info["p_max"])
    for d, h in handles.items():
        cache.save_pairs(h.folder, plist[d], {**info, "n_pairs": len(plist[d])})
    return handles
