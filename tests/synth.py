"""Synthetic multi-scene data for the bridge tests: random 3D points projected into ring cameras.

No real images or GPU needed; blank JPEGs are written so `image_dir` exists and has files to import.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from imc.matchset import FolderMatches, PairMatches

W, H, F = 640, 480, 768.0          # F = 1.2 * max(W, H): COLMAP's focal prior when EXIF is absent


def look_at(center: np.ndarray, target: np.ndarray):
    """World->camera (R, t) for a camera at `center` looking at `target` (OpenCV convention, +z forward)."""
    z = target - center
    z = z / np.linalg.norm(z)
    x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ center


def make_scene(rng, offset, n_cams=8, n_pts=300, radius=4.0, span_deg=70.0):
    pts = rng.uniform(-1, 1, (n_pts, 3)) + offset
    angles = np.deg2rad(np.linspace(-span_deg / 2, span_deg / 2, n_cams))
    cams = []
    for a in angles:
        c = offset + radius * np.array([np.sin(a), 0.15 * rng.uniform(-1, 1), np.cos(a)])
        cams.append(look_at(c, offset))
    return pts, cams


def project(pts, R, t):
    X = pts @ R.T + t
    z = X[:, 2]
    uv = np.stack([F * X[:, 0] / z + W / 2, F * X[:, 1] / z + H / 2], 1)
    ok = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv, ok


def make_folder(tmp: Path, seed=0, n_scenes=2, n_cams=8, n_distractors=3, noise_px=1.0, outlier_frac=0.1, n_clutter=100):
    """Return (FolderMatches, gt) where gt = {image name: (scene_index, R, t)}; distractors have scene -1."""
    rng = np.random.default_rng(seed)
    tmp = Path(tmp)
    img_dir = tmp / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    import cv2

    names, kps, gt, vis = [], {}, {}, {}   # vis[name] = (point ids in keypoint order -> keypoint index map)
    for s in range(n_scenes):
        pts, cams = make_scene(rng, offset=np.array([40.0 * s, 0, 0]), n_cams=n_cams)
        for c, (R, t) in enumerate(cams):
            n = f"s{s}_{c:02d}.jpg"
            uv, ok = project(pts, R, t)
            pid = np.flatnonzero(ok)
            kp = uv[pid] + rng.normal(0, noise_px, (len(pid), 2))
            clutter = rng.uniform([0, 0], [W, H], (n_clutter, 2))
            allkp = np.vstack([kp, clutter]).astype(np.float32)
            perm = rng.permutation(len(allkp))
            inv = np.argsort(perm)
            kps[n] = allkp[perm]
            vis[n] = (s, {int(p): int(inv[i]) for i, p in enumerate(pid)})
            gt[n] = (s, R, t)
            names.append(n)
    for d in range(n_distractors):
        n = f"zz_distractor{d}.jpg"
        kps[n] = rng.uniform([0, 0], [W, H], (400, 2)).astype(np.float32)
        vis[n] = (-1, {})
        gt[n] = (-1, None, None)
        names.append(n)
    for n in names:
        cv2.imwrite(str(img_dir / n), np.full((H, W, 3), 128, np.uint8))
    names.sort()
    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa, va = vis[a]
            sb, vb = vis[b]
            if sa == sb and sa >= 0:
                common = sorted(set(va) & set(vb))
                idx = np.array([[va[p], vb[p]] for p in common], np.uint32).reshape(-1, 2)
                n_bad = int(outlier_frac * len(idx))
                if n_bad:
                    bad = rng.choice(len(idx), n_bad, replace=False)
                    idx[bad, 1] = rng.integers(0, len(kps[b]), n_bad)
            else:
                m = 60
                idx = np.stack([rng.integers(0, len(kps[a]), m), rng.integers(0, len(kps[b]), m)], 1).astype(np.uint32)
            pairs[(a, b)] = PairMatches(idx)
    fm = FolderMatches("synthetic", img_dir, names, kps, pairs, {n: (W, H) for n in names})
    return fm, gt


def umeyama(src, dst):
    """Similarity (s, R, t) minimising ||dst - (s R src + t)||."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        Sg[2, 2] = -1
    R = U @ Sg @ Vt
    s = np.trace(np.diag(sig) @ Sg) / S.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def pose_errors(est: dict, gt: dict):
    """est/gt: name -> (R, t) world->camera. Returns (max rotation error in degrees, max centre error / ring radius 4)."""
    names = sorted(est)
    ce = np.array([-est[n][0].T @ est[n][1] for n in names])
    cg = np.array([-gt[n][0].T @ gt[n][1] for n in names])
    s, Ra, ta = umeyama(ce, cg)
    rot, cen = [], []
    for n, c in zip(names, ce):
        R_est = est[n][0] @ Ra.T                    # camera orientation expressed in the GT frame
        cosang = np.clip((np.trace(R_est @ gt[n][0].T) - 1) / 2, -1, 1)
        rot.append(np.degrees(np.arccos(cosang)))
        cen.append(np.linalg.norm(s * Ra @ c + ta - cg[names.index(n)]))
    return max(rot), max(cen) / 4.0
