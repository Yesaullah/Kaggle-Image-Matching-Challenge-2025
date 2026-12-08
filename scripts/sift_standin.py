"""SIFT (OpenCV) stand-in matcher: image folder -> FolderMatches in the M6 contract.

4096 keypoints sorted by response, detection at max side <= 1600 px then mapped back to original pixels
(+0.5: OpenCV puts pixel centres at integer coordinates, COLMAP at .5). RootSIFT descriptors,
ratio 0.8 + mutual nearest neighbour, exhaustive pairs. Caches the result per dataset under build/m6/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imc.matchset import FolderMatches, PairMatches, load_npz, save_npz  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAX_SIDE, N_KP, RATIO = 1600, 4096, 0.8


def extract(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    h, w = img.shape
    s = min(1.0, MAX_SIDE / max(h, w))
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=N_KP)
    kps, desc = sift.detectAndCompute(img, None)
    if desc is None or len(kps) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), (w, h)
    order = np.argsort([-k.response for k in kps])[:N_KP]
    pts = np.array([kps[i].pt for i in order], np.float64)
    # scale back to original resolution (detection image size / original) and shift to the corner convention
    sx, sy = w / img.shape[1], h / img.shape[0]
    pts = (pts + 0.5) * np.array([sx, sy])
    d = desc[order].astype(np.float32)
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9))     # RootSIFT
    return pts.astype(np.float32), d, (w, h)


def match(da, db):
    if len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), np.uint32)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(da, db, k=2)
    ba = bf.knnMatch(db, da, k=2)
    best_ba = {m[0].queryIdx: m[0].trainIdx for m in ba if len(m) == 2 and m[0].distance < RATIO * m[1].distance}
    out = [(m[0].queryIdx, m[0].trainIdx) for m in ab
           if len(m) == 2 and m[0].distance < RATIO * m[1].distance and best_ba.get(m[0].trainIdx) == m[0].queryIdx]
    return np.array(out, np.uint32).reshape(-1, 2)


def build(dataset: str, image_dir: Path | None = None, cache: Path | None = None, log=print) -> FolderMatches:
    image_dir = image_dir or ROOT / "data" / "train" / dataset
    cache = cache or ROOT / "build" / "m6" / f"{dataset}_sift.npz"
    if cache.exists():
        log(f"[sift] using cached {cache}")
        return load_npz(cache)
    names = sorted(p.name for p in image_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    t0 = time.time()
    kps, descs, sizes = {}, {}, {}
    for n in names:
        kps[n], descs[n], sizes[n] = extract(image_dir / n)
    log(f"[sift] {len(names)} images extracted in {time.time() - t0:.0f}s")
    pairs = {}
    t1 = time.time()
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            m = match(descs[a], descs[b])
            if len(m):
                pairs[(a, b)] = PairMatches(m)
        if i % 10 == 0:
            log(f"[sift] row {i}/{len(names)} {time.time() - t1:.0f}s")
    fm = FolderMatches(dataset, image_dir, names, kps, pairs, sizes)
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_npz(fm, cache)
    log(f"[sift] {len(pairs)} pairs with matches, total {time.time() - t0:.0f}s")
    return fm
