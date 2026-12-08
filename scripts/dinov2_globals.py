"""DINOv2 global descriptors for pair-policy evaluation (plan D5 candidate ii). Local, CPU, public weights.

python scripts/dinov2_globals.py [--images data/train] [--labels data/train_labels.csv] [--out build/m4/dinov2_globals.npz]
                                 [--size 448] [--side long|short] [--folders ETs stairs] [--limit-per-folder N]

Model: facebook/dinov2-base (Apache-2.0), fetched once from the Hugging Face hub into build/hf (nothing is uploaded).
Descriptor: [L2(CLS), L2(mean of patch tokens)] of the last (layer-normed) hidden state, concatenated and L2-normalised (1536-d, fp32).
Input: RGB decoded as imc.folders.read_rgb (stored pixel order), resized with INTER_AREA so that the chosen side
(`--side`, default long) equals `--size` (default 448), the other side scaled and both rounded down to a multiple of 14 (patch size).
Output npz: "<dataset>/<image>" -> (1536,) float32; resumable (re-run continues where it stopped); a sidecar .json records settings and timing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL = "facebook/dinov2-base"


def target_hw(h: int, w: int, size: int, side: str, patch: int = 14) -> tuple[int, int]:
    ref = max(h, w) if side == "long" else min(h, w)
    s = size / ref
    return max(patch, int(h * s) // patch * patch), max(patch, int(w * s) // patch * patch)


def describe_one(model, rgb: np.ndarray, size: int, side: str) -> np.ndarray:
    import cv2
    import torch

    h, w = rgb.shape[:2]
    th, tw = target_hw(h, w, size, side)
    x = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
    with torch.inference_mode():
        hs = model(pixel_values=t).last_hidden_state[0].float().numpy()
    cls, patch = hs[0], hs[1:].mean(0)

    def l2(v):
        return v / max(float(np.linalg.norm(v)), 1e-12)

    g = np.concatenate([l2(cls), l2(patch)])
    return (g / max(float(np.linalg.norm(g)), 1e-12)).astype(np.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="data/train")
    ap.add_argument("--labels", default="data/train_labels.csv")
    ap.add_argument("--out", default="build/m4/dinov2_globals.npz")
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--side", choices=["long", "short"], default="long")
    ap.add_argument("--folders", nargs="*")
    ap.add_argument("--limit-per-folder", type=int, help="every k-th image so that about N per folder are described")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--hf-home", default=str(ROOT / "build" / "hf"))
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HOME", a.hf_home)
    import torch
    from transformers import AutoModel

    from imc.folders import read_rgb

    if a.threads:
        torch.set_num_threads(a.threads)
    df = pd.read_csv(a.labels, usecols=["dataset", "image"])
    todo = []
    for ds, g in df.groupby("dataset", sort=True):
        if a.folders and ds not in a.folders:
            continue
        names = sorted(set(g.image.astype(str)))
        if a.limit_per_folder and len(names) > a.limit_per_folder:
            step = len(names) / a.limit_per_folder
            names = [names[int(k * step)] for k in range(a.limit_per_folder)]
        todo += [(ds, n) for n in names]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.is_file():
        with np.load(out) as z:
            done = {k: z[k] for k in z.files}
    model = AutoModel.from_pretrained(MODEL).eval()
    t0, n0 = time.time(), len(done)
    for k, (ds, n) in enumerate(todo):
        key = f"{ds}/{n}"
        if key in done:
            continue
        done[key] = describe_one(model, read_rgb(Path(a.images) / ds / n), a.size, a.side)
        if (len(done) - n0) % 50 == 0 or k == len(todo) - 1:
            np.savez(out, **done)
            rate = (time.time() - t0) / max(1, len(done) - n0)
            print(f"{len(done)}/{len(todo)} images, {rate:.2f} s/image, elapsed {time.time() - t0:.0f}s", flush=True)
    np.savez(out, **done)
    meta = {"model": MODEL, "size": a.size, "side": a.side, "descriptor": "L2([L2(cls), L2(mean patch)]), 1536-d fp32", "images": len(done),
            "requested": len(todo), "folders": sorted({k.split('/')[0] for k in done}), "seconds_this_run": round(time.time() - t0, 1),
            "limit_per_folder": a.limit_per_folder, "torch": torch.__version__}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
