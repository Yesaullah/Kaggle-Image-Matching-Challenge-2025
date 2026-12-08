"""Keypoint detectors, FlexGlue descriptor maps and global descriptors (M4, plan D2/D3).

torch, cv2, dad, lightglue and flexglue are imported lazily, so `import imc.features` works in an
environment without torch (the orchestration tests and the project .venv).

Detector interface (all adapters):
    detect(rgb uint8 HxWx3) -> (kp (N, 2) float32, scores (N,) float32)
Keypoints are in original-image pixels, COLMAP corner convention (the top-left corner of the first
pixel is (0, 0)), sorted by score descending, with score <= 0 or non-finite points dropped, then
clipped to [0, w] x [0, h]. Because the sort is by score and the detectors' probabilities do not
depend on k, `detect(n=10000)[:4096]` equals `detect(n=4096)`.
"""
from __future__ import annotations

import hashlib
import os
from importlib import import_module, metadata
from pathlib import Path

import numpy as np

CACHE_FEATURE_VERSION = 1  # bump when anything in this file changes stored values
SCORE_FILTER = "sort_desc;drop_score<=0_or_nonfinite;clip_to_image"
GLOBAL_MODEL_ID = "flexglue_gem"
DESCRIBE_MODES = ("native", "area512")


# ---------------------------------------------------------------- shared post-processing
def finalize_keypoints(kp, scores, w, h, sort=True):
    """Sort by score (descending, ties by y then x), drop score <= 0 / non-finite, clip to the image."""
    kp = np.asarray(kp, dtype=np.float32).reshape(-1, 2)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    # exact score ties (plateaus) come out of topk in a k-dependent order: break them by position
    if sort:
        order = np.lexsort((kp[:, 0], kp[:, 1], -scores))
        kp, scores = kp[order], scores[order]
    keep = np.isfinite(scores) & (scores > 0) & np.isfinite(kp).all(1)
    kp, scores = kp[keep], scores[keep]
    kp = np.stack([np.clip(kp[:, 0], 0, w), np.clip(kp[:, 1], 0, h)], 1).astype(np.float32)
    return np.ascontiguousarray(kp), np.ascontiguousarray(scores)


def _torch():
    return import_module("torch")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


_SHA_CACHE: dict = {}


def cached_sha256(path):
    key = str(Path(path).resolve())
    if key not in _SHA_CACHE:
        _SHA_CACHE[key] = sha256_file(path)
    return _SHA_CACHE[key]


def dist_version(name):
    try:
        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def dist_origin(name):
    """Commit or URL a package was installed from, when pip recorded it (direct_url.json)."""
    try:
        import json

        text = metadata.distribution(name).read_text("direct_url.json")
        if not text:
            return None
        info = json.loads(text)
        return (info.get("vcs_info") or {}).get("commit_id") or info.get("url")
    except Exception:  # noqa: BLE001
        return None


def _device(device):
    return _torch().device(device)


def _setup_determinism(device):
    torch = _torch()
    if torch.device(device).type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------- detectors
def dad_prepare(dad_model, rgb, device):
    """The steps of DaD's load_image, from an already decoded array."""
    torch = _torch()
    from PIL import Image

    pil = Image.fromarray(rgb)
    w, h = pil.size
    scale = dad_model.resize / max(w, h)
    w2, h2 = int((scale * w) // 8 * 8), int((scale * h) // 8 * 8)
    arr = np.array(pil.resize((w2, h2))) / 255.0
    return dad_model.normalizer(torch.from_numpy(arr).permute(2, 0, 1)).float().to(device)[None]


def dad_infer(dad_model, tensor, rgb, n):
    """Keypoints (1, n, 2) in corner pixels of the original image, best first, and probabilities."""
    out = dad_model.detect({"image": tensor}, num_keypoints=n)
    h, w = rgb.shape[:2]
    return dad_model.to_pixel_coords(out["keypoints"], h, w).float(), out["keypoint_probs"]


class DaDDetector:
    name = "dad"

    def __init__(self, weights_path, n_max=10000, resize=1024, device="cpu"):
        torch = _torch()
        weights_path = Path(weights_path)
        assert weights_path.is_file(), f"DaD weights not found: {weights_path}"  # never a URL fallback
        self.weights_path, self.n_max, self.resize = weights_path, int(n_max), int(resize)
        self.device = _device(device)
        _setup_determinism(self.device)
        # load_DaD(weights_path=...) hands the path to torch.hub.load_state_dict_from_url, which treats
        # it as a URL; so build the model without weights and load the local file ourselves.
        model = import_module("dad").load_DaD(resize=self.resize, pretrained=False)
        try:
            state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001  # older pickles; the file is our own pinned download
            state = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        model.load_state_dict(state)
        model = model.to(self.device).eval()
        if self.device.type == "cpu":  # float16 autocast is very slow (and unsupported) on CPU
            for module in model.modules():
                if hasattr(module, "amp"):
                    module.amp = False
        self.model = model

    def detect(self, rgb, n_max=None):
        torch = _torch()
        n = int(n_max or self.n_max)
        h, w = rgb.shape[:2]
        with torch.inference_mode():
            tensor = dad_prepare(self.model, rgb, self.device)
            n = min(n, int(tensor.shape[-1] * tensor.shape[-2]))  # topk needs k <= H*W
            kp, probs = dad_infer(self.model, tensor, rgb, n)
        return finalize_keypoints(kp[0].cpu().numpy(), probs[0].float().cpu().numpy(), w, h)

    def fingerprint(self):
        return {"detector": "dad", "dad_version": dist_version("dad-detector"),
                "dad_origin": dist_origin("dad-detector"), "weights_sha256": cached_sha256(self.weights_path)}


class AlikedDetector:
    name = "aliked"

    def __init__(self, n_max=10000, resize=1024, device="cpu", offset=(0.0, 0.0), torch_home=None,
                 model_name="aliked-n16"):
        torch = _torch()
        if torch_home is not None:
            os.environ["TORCH_HOME"] = str(torch_home)
            torch.hub.set_dir(str(Path(torch_home) / "hub"))
        ckpt = Path(torch.hub.get_dir()) / "checkpoints" / f"{model_name}.pth"
        assert ckpt.is_file(), f"ALIKED weights not in the torch hub cache: {ckpt}"  # no download
        self.weights_path = ckpt
        self.n_max, self.resize, self.offset = int(n_max), int(resize), (float(offset[0]), float(offset[1]))
        self.device = _device(device)
        _setup_determinism(self.device)
        self.model_name = model_name
        self._models = {}

    def _model(self, n):
        # max_num_keypoints is baked into the DKD module, so one instance per n.
        if n not in self._models:
            ALIKED = import_module("lightglue").ALIKED
            self._models[n] = ALIKED(model_name=self.model_name, origin="corner", max_num_keypoints=n,
                                     detection_threshold=0.0).eval().to(self.device)
        return self._models[n]

    def detect(self, rgb, n_max=None):
        torch = _torch()
        n = int(n_max or self.n_max)
        h, w = rgb.shape[:2]
        model = self._model(n)
        with torch.inference_mode():
            img = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float().div_(255)
            out = model.extract(img, resize=self.resize)
        kp = out["keypoints"][0].float().cpu().numpy() - np.asarray(self.offset, dtype=np.float32)
        # ALIKED selects by NMS score (topk) but reports a different, interpolated score per keypoint; sorting by the
        # reported score would break prefix-safety (the top-4096 sets differ), so the model's rank order is kept.
        return finalize_keypoints(kp, out["keypoint_scores"][0].float().cpu().numpy(), w, h, sort=False)

    def fingerprint(self):
        return {"detector": "aliked", "model_name": self.model_name, "origin": "corner", "order": "model_topk_rank",
                "offset": list(self.offset), "lightglue_version": dist_version("lightglue"),
                "lightglue_origin": dist_origin("lightglue"), "weights_sha256": cached_sha256(self.weights_path)}


# ---------------------------------------------------------------- FlexGlue
def load_flexglue(weights_path, device="cpu", mp="float16", **kw):
    weights_path = Path(weights_path)
    assert weights_path.is_file(), f"FlexGlue weights not found: {weights_path}"  # else: silent URL download
    FlexGlue = import_module("flexglue").FlexGlue
    model = FlexGlue(weights=str(weights_path), mp=mp, **kw).eval()
    return model.to(_torch().device(device))


def describe(matcher, rgb, mode="area512"):
    """Dense FlexGlue features for one image plus the frame they cover.

    native : the full image goes in, FlexGlue resizes it internally (bilinear, no antialiasing).
    area512: cv2 INTER_AREA to matcher.conf.describe_resize (h, w) on the CPU, then described; the
             returned image_size is the ORIGINAL (w, h), so the map covers the full frame and
             keypoints normalise identically to `native`.
    Returns {"features": fp32 (1, C, h', w'), "image_size": (1, 2)}.
    """
    import cv2

    torch = _torch()
    if mode not in DESCRIBE_MODES:
        raise ValueError(f"describe mode {mode!r} not in {DESCRIBE_MODES}")
    dev = next(matcher.parameters()).device
    h, w = rgb.shape[:2]
    rs = matcher.conf.describe_resize
    if mode == "area512":
        img = np.ascontiguousarray(cv2.resize(rgb, (int(rs[1]), int(rs[0])), interpolation=cv2.INTER_AREA))
    else:
        img = rgb
    tensor = torch.from_numpy(img).to(dev).permute(2, 0, 1).float().div_(255)
    with torch.inference_mode():
        out = matcher.descriptor.describe(tensor, resize=rs)
    feats = out["features"].float()
    size = out["image_size"].float()
    if mode == "area512":
        size = torch.tensor([[float(w), float(h)]], dtype=size.dtype, device=size.device)
    return {"features": feats, "image_size": size}


def to_storage(features):
    """(1, C, h, w) or (C, h, w) fp32 tensor -> (C, h, w) float16 numpy."""
    f = features[0] if features.dim() == 4 else features
    return f.detach().cpu().numpy().astype(np.float16)


def from_storage(arr, device="cpu"):
    """(C, h, w) float16 numpy -> (1, C, h, w) fp32 tensor on the device."""
    torch = _torch()
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device).float()[None]


def gem(feat, p=3.0, eps=1e-6, mode="clamp"):
    """GeM over H, W per channel: (mean(clamp(x, eps)^p))^(1/p), then L2 normalise. feat: (C, h, w).

    FlexGlue maps are signed (about half the values are negative, mean ~0), and the clamp discards the
    negatives. mode="posneg" pools relu(x) and relu(-x) separately and concatenates them (2C values).
    """
    torch = _torch()
    f = feat.float()

    def pool(x):
        return x.clamp(min=eps).pow(p).mean(dim=(-2, -1)).pow(1.0 / p)

    x = pool(f) if mode == "clamp" else torch.cat([pool(f), pool(-f)])
    return torch.nn.functional.normalize(x, dim=0)


# ---------------------------------------------------------------- moved from notebooks/m3_smoke.py
def safe_match(matcher, d0, d1, **conf):
    """Sparse match that tolerates empty keypoint sets: no matches, covisibility from the dense maps alone."""
    torch = _torch()
    m, n = d0["keypoints"].shape[1], d1["keypoints"].shape[1]
    if m and n:
        return matcher.match(d0, d1, sparse=True, **conf)
    c = matcher.resolve_conf(conf)
    a, b = matcher.describe_inputs(d0, d1, c)
    context = matcher.decode_pair(a, b, c)
    f = d0["keypoints"]
    return {"matches0": f.new_full((1, m), -1, dtype=torch.long), "matches1": f.new_full((1, n), -1, dtype=torch.long),
            "matching_scores0": f.new_zeros((1, m)), "matching_scores1": f.new_zeros((1, n)),
            "covisibility_score": context.covisibility_score, "stop_layer": context.layer}


def match_set(pred):
    m = pred["matches0"][0].cpu().numpy()
    i = np.nonzero(m > -1)[0]
    return np.stack([i, m[i]], 1)


def rotation_angle(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def geometry(pred, d0, d1, gt=None):
    """F-matrix MAGSAC inliers at 2 px of a 1024 px long side; rotation error from E with assumed f."""
    import cv2

    m = match_set(pred)
    size0, size1 = d0["image_size"][0].cpu().numpy(), d1["image_size"][0].cpu().numpy()
    out = {"matches": len(m), "inliers": 0, "inlier_ratio": 0.0}
    if gt is not None:
        out["rotation_error_deg"] = None
    if len(m) < 8:
        return out
    p0 = d0["keypoints"][0].cpu().numpy()[m[:, 0]].astype(np.float64)
    p1 = d1["keypoints"][0].cpu().numpy()[m[:, 1]].astype(np.float64)
    thr = 2.0 * float(max(size0.max(), size1.max())) / 1024
    cv2.setRNGSeed(0)
    F, mask = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, thr, 0.999, 10000)
    if F is not None and mask is not None:
        out["inliers"] = int(mask.sum())
        out["inlier_ratio"] = float(mask.sum() / len(m))
    if gt is not None:
        f0, f1 = 1.2 * float(size0.max()), 1.2 * float(size1.max())  # assumed focal lengths
        n0, n1 = (p0 - size0 / 2) / f0, (p1 - size1 / 2) / f1
        cv2.setRNGSeed(0)
        E, mask_e = cv2.findEssentialMat(n0, n1, np.eye(3), method=cv2.USAC_MAGSAC, prob=0.999,
                                         threshold=thr / ((f0 + f1) / 2))
        if E is not None and E.shape[0] >= 3:
            _, Rot, _, _ = cv2.recoverPose(E[:3], n0, n1, np.eye(3), mask=mask_e.copy())
            out["rotation_error_deg"] = rotation_angle(Rot, gt)
    return out


# ---------------------------------------------------------------- Extractor (protocol with imc.workers / imc.cache)
class Extractor:
    """Per-image feature extraction: detector + FlexGlue map + GeM global descriptor.

    `__call__(rgb)` -> {"kp": (N,2) f32, "scores": (N,) f32, "desc": (C,h,w) f16 or None,
                        "glob": (C,) f32 or None}
    `fingerprint_inputs()` -> dict that goes into the cache fingerprint (json-serialisable).
    """

    def __init__(self, detector="dad", dad_weights=None, aliked_torch_home=None, aliked_offset=(0.0, 0.0),
                 flexglue_weights=None, n_max=10000, detect_resize=1024, describe_input="area512",
                 device="cpu", gem_p=3.0, gem_mode="clamp", flexglue_kw=None, mp="float16"):
        torch = _torch()
        self.device = torch.device(device)
        _setup_determinism(self.device)
        self.n_max, self.detect_resize = int(n_max), int(detect_resize)
        self.describe_input, self.gem_p, self.gem_mode = describe_input, float(gem_p), gem_mode
        if describe_input not in DESCRIBE_MODES:
            raise ValueError(f"describe_input {describe_input!r} not in {DESCRIBE_MODES}")
        if detector == "dad":
            self.detector = DaDDetector(dad_weights, self.n_max, self.detect_resize, device)
        elif detector == "aliked":
            self.detector = AlikedDetector(self.n_max, self.detect_resize, device, aliked_offset, aliked_torch_home)
        else:
            raise ValueError(f"unknown detector {detector!r}")
        self.flexglue_weights = Path(flexglue_weights) if flexglue_weights else None
        self.matcher = (load_flexglue(self.flexglue_weights, device, mp, **(flexglue_kw or {}))
                        if self.flexglue_weights else None)
        self._fp = None

    def fingerprint_inputs(self):
        if self._fp is None:
            fp = {
                **self.detector.fingerprint(),
                "n_max": self.n_max, "detect_resize": self.detect_resize, "score_filter": SCORE_FILTER,
                "rotation": 0, "features_version": CACHE_FEATURE_VERSION,
                "describe_input": self.describe_input,
                "describe_resize": list(map(int, self.matcher.conf.describe_resize)) if self.matcher else None,
                "flexglue_sha256": cached_sha256(self.flexglue_weights) if self.flexglue_weights else None,
                "flexglue_version": dist_version("flexglue"), "flexglue_origin": dist_origin("flexglue"),
                "global_model": GLOBAL_MODEL_ID, "gem_p": self.gem_p, "gem_mode": self.gem_mode, "desc_dtype": "float16",
                "torch_version": dist_version("torch"),
            }
            self._fp = fp
        return dict(self._fp)

    def __call__(self, rgb):
        torch = _torch()
        with torch.inference_mode():
            kp, scores = self.detector.detect(rgb)
            desc = glob = None
            if self.matcher is not None:
                feats = describe(self.matcher, rgb, self.describe_input)["features"]
                glob = gem(feats[0], self.gem_p, mode=self.gem_mode).cpu().numpy().astype(np.float32)
                desc = to_storage(feats)
        return {"kp": kp, "scores": scores, "desc": desc, "glob": glob}
