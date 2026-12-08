"""M4 plan D7: settle the ALIKED (and DaD, as control) keypoint coordinate convention on CPU.

Run with the torch env:  build\\m3venv\\Scripts\\python.exe scripts\\aliked_convention.py

Test A  synthetic sub-pixel targets (Gaussian blobs bright/dark, checkerboard X-corners) at known
        corner-convention positions, at 1024x768 (no internal resize) and 2048x1536 (resize + scale_keypoints).
        Residual = detection - truth, per axis (mutual NN within 3 px).
Test B  real images, full 2048x1536 vs exact 2x INTER_AREA half: corner convention predicts x_full = 2 x_half,
        a centre-convention slip would show +0.5. Residual = x_full - 2 x_half.
Test C  real images at 1024x768, flip-x and flip-y separately (corner: x -> W - x). Residual histograms.
Rule (fixed in the plan): a consistent per-axis offset |delta| > 0.25 px in A (both sizes, same sign) and not
contradicted by B -> the adapter subtracts delta; otherwise 0.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from math import erf
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from imc import features as F  # noqa: E402

THRESH = 0.25
GATE = 3.0


# ------------------------------------------------------------------ synthetic targets
def _erf(x):
    return np.vectorize(erf)(x)


def synth_image(kind, w, h, seed, scale):
    """Returns (uint8 HxWx3, truth (N,2) float64 in corner convention). scale 1 = 1024x768 design."""
    rng = np.random.default_rng(seed)
    base = 0.15 if kind != "dark" else 0.85
    img = np.full((h, w), base if kind != "xcorner" else 0.5, np.float64)
    spacing = 48.0 * scale
    pts = []
    for gy in np.arange(spacing, h - spacing / 2, spacing):
        for gx in np.arange(spacing, w - spacing / 2, spacing):
            cx = gx + rng.uniform(-0.3, 0.3) * spacing
            cy = gy + rng.uniform(-0.3, 0.3) * spacing
            pts.append((cx, cy))
    pts = np.array(pts)
    for cx, cy in pts:
        if kind in ("bright", "dark"):
            sig = rng.uniform(1.5, 2.0) * scale
            r = int(np.ceil(4 * sig))
            x0, y0 = int(cx) - r, int(cy) - r
            xs = np.arange(x0, x0 + 2 * r + 2) + 0.5  # pixel centres (corner convention)
            ys = np.arange(y0, y0 + 2 * r + 2) + 0.5
            g = np.exp(-((xs[None] - cx) ** 2 + (ys[:, None] - cy) ** 2) / (2 * sig**2))
            sl = (slice(y0, y0 + len(ys)), slice(x0, x0 + len(xs)))
            img[sl] += (0.6 if kind == "bright" else -0.6) * g
        else:
            sig = 1.0 * scale
            r = int(np.ceil(12 * scale))
            x0, y0 = int(cx) - r, int(cy) - r
            xs = np.arange(x0, x0 + 2 * r + 2) + 0.5
            ys = np.arange(y0, y0 + 2 * r + 2) + 0.5
            ex = _erf((xs - cx) / (np.sqrt(2) * sig))
            ey = _erf((ys - cy) / (np.sqrt(2) * sig))
            env = np.exp(-((xs[None] - cx) ** 2 + (ys[:, None] - cy) ** 2) / (2 * (6 * scale) ** 2))
            sl = (slice(y0, y0 + len(ys)), slice(x0, x0 + len(xs)))
            img[sl] += 0.4 * ex[None] * ey[:, None] * env
    img += rng.normal(0, 2 / 255, img.shape)
    u8 = np.clip(np.round(img * 255), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(u8[..., None], 3, 2)), pts


# ------------------------------------------------------------------ matching + stats
def mutual_nn(a, b, gate=GATE):
    """Indices (ia, ib) of mutual nearest neighbours of a in b within gate px."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    d = np.linalg.norm(a[:, None, :].astype(np.float64) - b[None].astype(np.float64), axis=2)
    nn_ab, nn_ba = d.argmin(1), d.argmin(0)
    ia = np.arange(len(a))
    ok = (nn_ba[nn_ab] == ia) & (d[ia, nn_ab] < gate)
    return ia[ok], nn_ab[ok]


def stats(res):
    res = np.asarray(res, np.float64).reshape(-1, 2)
    if len(res) == 0:
        return {"n": 0}
    iqr = lambda v: float(np.subtract(*np.percentile(v, [75, 25])))  # noqa: E731
    return {"n": int(len(res)), "median_x": round(float(np.median(res[:, 0])), 4),
            "median_y": round(float(np.median(res[:, 1])), 4), "iqr_x": round(iqr(res[:, 0]), 4),
            "iqr_y": round(iqr(res[:, 1]), 4)}


def hist(v, lo=-1.5, hi=1.5, step=0.25):
    edges = np.arange(lo, hi + 1e-9, step)
    counts, _ = np.histogram(np.clip(v, lo, hi), edges)
    return {f"{a:+.2f}": int(c) for a, c in zip(edges[:-1], counts)}


def read_rgb(path):
    import cv2

    im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    return np.ascontiguousarray(im[..., ::-1])


def real_images(train, names, size):
    import cv2

    out = []
    for rel in names:
        rgb = read_rgb(train / rel)
        out.append((rel, cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)))
    return out


# ------------------------------------------------------------------ the tests
def test_a(det):
    out = {}
    for tag, (w, h, s) in {"1024x768": (1024, 768, 1.0), "2048x1536": (2048, 1536, 2.0)}.items():
        allres, per = [], {}
        for k, kind in enumerate(("bright", "dark", "xcorner")):
            rgb, truth = synth_image(kind, w, h, 100 + k, s)
            kp, _ = det.detect(rgb)
            ia, ib = mutual_nn(truth, kp)
            r = kp[ib].astype(np.float64) - truth[ia]
            per[kind] = stats(r)
            allres.append(r)
        out[tag] = {"all": stats(np.concatenate(allres)), "by_kind": per}
    return out


def test_b(det, imgs_full):
    import cv2

    res = []
    for rel, full in imgs_full:
        half = cv2.resize(full, (full.shape[1] // 2, full.shape[0] // 2), interpolation=cv2.INTER_AREA)
        kf, _ = det.detect(full)
        kh, _ = det.detect(half)
        ia, ib = mutual_nn(kf, kh * 2.0)
        res.append(kf[ia].astype(np.float64) - 2.0 * kh[ib])
    r = np.concatenate(res)
    return {**stats(r), "hist_x": hist(r[:, 0]), "hist_y": hist(r[:, 1])}


def test_c(det, imgs):
    fx, fy = [], []
    for rel, rgb in imgs:
        h, w = rgb.shape[:2]
        ka, _ = det.detect(rgb)
        kx, _ = det.detect(np.ascontiguousarray(rgb[:, ::-1]))
        ky, _ = det.detect(np.ascontiguousarray(rgb[::-1]))
        ia, ib = mutual_nn(np.stack([w - ka[:, 0], ka[:, 1]], 1), kx)
        fx.append(kx[ib].astype(np.float64) - np.stack([w - ka[ia, 0], ka[ia, 1]], 1))
        ia, ib = mutual_nn(np.stack([ka[:, 0], h - ka[:, 1]], 1), ky)
        fy.append(ky[ib].astype(np.float64) - np.stack([ka[ia, 0], h - ka[ia, 1]], 1))
    fx, fy = np.concatenate(fx), np.concatenate(fy)
    return {"flip_x": {**stats(fx), "hist_x": hist(fx[:, 0])}, "flip_y": {**stats(fy), "hist_y": hist(fy[:, 1])}}


def decide(a, b):
    """Per-axis offset to subtract, by the rule fixed in the plan.

    A constant offset is only applied when it is the same everywhere in A: every blob kind with >= 30 matches,
    at both sizes, has |median| > THRESH with the same sign and values within THRESH of each other (a
    detector-frame bias that doubles at 2048 px or flips sign between structures is not a convention), and B
    (scale consistency) does not contradict it (|median| <= THRESH).
    """
    off = []
    for ax in ("x", "y"):
        vals = [s[f"median_{ax}"] for size in a.values() for s in size["by_kind"].values() if s.get("n", 0) >= 30]
        consistent = (len(vals) >= 2 and all(abs(v) > THRESH for v in vals) and len({np.sign(v) for v in vals}) == 1
                      and max(vals) - min(vals) <= THRESH)
        contradicted_b = abs(b[f"median_{ax}"]) > THRESH
        off.append(round(float(np.mean(vals)), 3) if consistent and not contradicted_b else 0.0)
    return off


def main():
    ap = argparse.ArgumentParser()
    b = ROOT / "build" / "m3_local" / "input" / "builder"
    ap.add_argument("--dad-weights", default=str(b / "cache" / "torch" / "hub" / "checkpoints" / "dad.pth"))
    ap.add_argument("--torch-home", default=str(b / "cache" / "torch"))
    ap.add_argument("--train", default=str(ROOT / "data" / "train"))
    ap.add_argument("--out", default=str(ROOT / "build" / "m4" / "aliked_convention.json"))
    ap.add_argument("--n-max", type=int, default=3000)
    ap.add_argument("--images", nargs="*", default=["imc2023_haiper/bike_image_004.png",
                                                    "stairs/stairs_split_1_1710453576271.png",
                                                    "pt_stpeters_stpauls/st_pauls_cathedral_00162897_2573777698.png"])
    args = ap.parse_args()
    train = Path(args.train)
    full = real_images(train, args.images, (2048, 1536))
    nat = real_images(train, args.images, (1024, 768))
    dets = {"aliked": F.AlikedDetector(n_max=args.n_max, device="cpu", torch_home=args.torch_home),
            "dad": F.DaDDetector(args.dad_weights, n_max=args.n_max, device="cpu")}
    result = {"threshold_px": THRESH, "gate_px": GATE, "n_max": args.n_max, "images": args.images}
    for name, det in dets.items():
        t0 = time.time()
        a, bb, c = test_a(det), test_b(det, full), test_c(det, nat)
        result[name] = {"A_synthetic": a, "B_scale_2x": bb, "C_flips": c, "offset_rule_xy": decide(a, bb),
                        "seconds": round(time.time() - t0, 1)}
        print(name, json.dumps({k: result[name][k] for k in ("offset_rule_xy", "seconds")}), flush=True)
    result["decision"] = {"aliked_offset_xy": result["aliked"]["offset_rule_xy"],
                          "dad_offset_xy_control": result["dad"]["offset_rule_xy"]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
