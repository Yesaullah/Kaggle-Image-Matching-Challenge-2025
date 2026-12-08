"""On-disk feature cache: <root>/<dataset>/<fingerprint>/{kp,desc,glob}/<i:05d>.*, manifest.json, pairs.*

Every file is written atomically (temp file in the same directory, then os.replace), so concurrent
writers are safe and a crash never leaves a half-written file. A per-image kp file is written LAST, so
"kp file exists and is not marked failed" means the image is complete (resumable runs).
On Windows os.replace fails onto a file that is memory-mapped: do not hold mmaps while re-writing.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .matchset import FolderMatches
from .pairs import PairList

CACHE_VERSION = 1


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def fingerprint(inputs: dict) -> str:
    """sha1 of a canonical JSON of the inputs plus CACHE_VERSION."""
    s = json.dumps({"inputs": inputs, "cache_version": CACHE_VERSION}, sort_keys=True, separators=(",", ":"), default=_default)
    return hashlib.sha1(s.encode()).hexdigest()


def folder_dir(root: str | Path, dataset: str, fp: str) -> Path:
    return Path(root) / dataset / fp


def _atomic(path: Path, write: Callable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as f:              # file object: numpy never appends its own suffix
            write(f)
        for k in range(8):                      # Windows: os.replace can fail briefly if a reader/writer holds the target
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if k == 7:
                    raise
                time.sleep(0.05 * (k + 1))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _p(folder, sub: str, i: int, ext: str) -> Path:
    return Path(folder) / sub / f"{i:05d}.{ext}"


def write_keypoints(folder, i: int, kp: np.ndarray, scores: np.ndarray, failed: bool = False) -> None:
    kp = np.asarray(kp, np.float32).reshape(-1, 2)
    scores = np.asarray(scores, np.float32).reshape(-1)
    if len(kp) != len(scores):
        raise ValueError("kp and scores length mismatch")
    extra = {"failed": np.ones(1, np.uint8)} if failed else {}
    _atomic(_p(folder, "kp", i, "npz"), lambda f: np.savez(f, kp=kp, scores=scores, **extra))


def write_descriptors(folder, i: int, desc: np.ndarray) -> None:
    d = np.ascontiguousarray(desc, np.float16)
    _atomic(_p(folder, "desc", i, "npy"), lambda f: np.save(f, d))


def write_global(folder, i: int, g: np.ndarray) -> None:
    g = np.ascontiguousarray(g, np.float32).reshape(-1)
    _atomic(_p(folder, "glob", i, "npy"), lambda f: np.save(f, g))


def write_image(folder, i: int, out: dict) -> None:
    """Write one extractor output (keys kp, scores, desc|None, glob|None); the kp file goes last."""
    if out.get("desc") is not None:
        write_descriptors(folder, i, out["desc"])
    if out.get("glob") is not None:
        write_global(folder, i, out["glob"])
    write_keypoints(folder, i, out["kp"], out["scores"])


def write_failed(folder, i: int) -> None:
    """Failed image: 0 keypoints, flagged so that a resumed run retries it."""
    write_keypoints(folder, i, np.zeros((0, 2), np.float32), np.zeros(0, np.float32), failed=True)


def read_keypoint_file(folder, i: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """(kp, scores, failed)."""
    with np.load(_p(folder, "kp", i, "npz")) as z:
        return z["kp"], z["scores"], "failed" in z.files


def is_done(folder, i: int) -> bool:
    if not _p(folder, "kp", i, "npz").is_file():
        return False
    try:
        return not read_keypoint_file(folder, i)[2]
    except Exception:
        return False


def write_manifest(folder, manifest: dict) -> None:
    b = json.dumps(manifest, indent=1, default=_default).encode()
    _atomic(Path(folder) / "manifest.json", lambda f: f.write(b))


def read_manifest(folder) -> dict:
    return json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))


def load_keypoints(folder, n: int | None = None) -> dict[str, np.ndarray]:
    """name -> (N,2) float32 keypoints; n keeps only the first n (the score-sorted prefix)."""
    out = {}
    for i, name in enumerate(read_manifest(folder)["images"]):
        kp = read_keypoint_file(folder, i)[0]
        out[name] = np.ascontiguousarray(kp if n is None else kp[:n], np.float32)
    return out


def load_descriptor(folder, i: int, mmap: bool = True) -> np.ndarray:
    return np.load(_p(folder, "desc", i, "npy"), mmap_mode="r" if mmap else None)


def load_descriptors(folder, idx: Iterable[int], mmap: bool = True) -> list[np.ndarray]:
    return [load_descriptor(folder, int(i), mmap) for i in idx]


def load_globals(folder, n: int) -> list[np.ndarray | None]:
    """Global descriptor per image index (None where missing)."""
    out = []
    for i in range(n):
        p = _p(folder, "glob", i, "npy")
        out.append(np.load(p) if p.is_file() else None)
    return out


def save_pairs(folder, pl: PairList, meta: dict | None = None) -> None:
    _atomic(Path(folder) / "pairs.npz",
            lambda f: np.savez(f, i=pl.i, j=pl.j, priority=pl.priority, source=pl.source, sim=pl.sim))
    b = json.dumps(meta or {}, indent=1, default=_default).encode()
    _atomic(Path(folder) / "pairs.json", lambda f: f.write(b))


def load_pairs(folder) -> PairList:
    with np.load(Path(folder) / "pairs.npz") as z:
        return PairList(z["i"], z["j"], z["priority"], z["source"], z["sim"])


def load_pairs_meta(folder) -> dict:
    return json.loads((Path(folder) / "pairs.json").read_text(encoding="utf-8"))


def to_folder_matches(folder, n: int | None = None) -> FolderMatches:
    """FolderMatches skeleton (keypoints + image_sizes, no pairs) that passes matchset.validate."""
    m = read_manifest(folder)
    sizes = {k: (int(v[0]), int(v[1])) for k, v in m["sizes"].items()}
    return FolderMatches(m["dataset"], Path(m["image_dir"]), list(m["images"]), load_keypoints(folder, n), {}, sizes)
