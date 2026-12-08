"""imc.features: detectors, describe frames, score filter, ALIKED convention pin.

The torch tests are marked `slow` and skip themselves when torch or the weights are missing (the project
.venv has no torch). Run them with (m3venv python):  build/m3venv/Scripts/python.exe -m pytest tests/test_features.py -m slow
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from imc import features as F  # noqa: E402

BUILDER = ROOT / "build" / "m3_local" / "input" / "builder"
DAD_W = Path(os.environ.get("IMC_DAD_WEIGHTS", BUILDER / "cache" / "torch" / "hub" / "checkpoints" / "dad.pth"))
FG_W = Path(os.environ.get("IMC_FLEXGLUE_WEIGHTS", BUILDER / "weights" / "flexglue.pth"))
TORCH_HOME = Path(os.environ.get("IMC_TORCH_HOME", BUILDER / "cache" / "torch"))
IMAGE = ROOT / "data" / "train" / "ETs" / "another_et_another_et001.png"


# ---------------------------------------------------------------- no torch needed
def test_finalize_keypoints_sort_filter_clip():
    kp = np.array([[1, 1], [5, 5], [3, 3], [np.nan, 2], [-4, 20], [7, 7]], np.float32)
    sc = np.array([0.5, 0.0, 0.9, 0.7, 0.6, np.nan], np.float32)
    k, s = F.finalize_keypoints(kp, sc, w=10, h=10)
    assert s.tolist() == pytest.approx([0.9, 0.6, 0.5])  # sorted desc; 0, nan score and nan point dropped
    assert k[1].tolist() == [0.0, 10.0]  # clipped to [0, w] x [0, h]
    assert k.dtype == np.float32 and s.dtype == np.float32


def test_import_without_torch():
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    if not py.exists():
        pytest.skip("no project .venv")
    code = "import sys; import imc.features; assert 'torch' not in sys.modules; print('ok')"
    out = subprocess.run([str(py), "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


# ---------------------------------------------------------------- torch + weights
@pytest.fixture(scope="module")
def torch_env():
    pytest.importorskip("torch")
    import cv2  # noqa: F401

    for p in (DAD_W, FG_W, IMAGE):
        if not p.is_file():
            pytest.skip(f"missing {p}")
    return True


@pytest.fixture(scope="module")
def rgb(torch_env):
    import cv2

    return np.ascontiguousarray(cv2.imread(str(IMAGE))[..., ::-1])


@pytest.fixture(scope="module")
def dad(torch_env):
    return F.DaDDetector(DAD_W, n_max=10000, device="cpu")


@pytest.fixture(scope="module")
def aliked(torch_env):
    if not (TORCH_HOME / "hub" / "checkpoints" / "aliked-n16.pth").is_file():
        pytest.skip("no ALIKED weights")
    return F.AlikedDetector(n_max=10000, device="cpu", torch_home=TORCH_HOME)


@pytest.mark.slow
@pytest.mark.parametrize("which", ["dad", "aliked"])
def test_prefix_and_determinism(which, request, rgb):
    det = request.getfixturevalue(which)
    kp10, s10 = det.detect(rgb)
    kp4, s4 = det.detect(rgb, n_max=4096)
    assert len(kp4) <= 4096 and len(kp10) >= len(kp4)
    n = len(kp4)
    assert np.allclose(kp10[:n], kp4, atol=1e-4) and np.allclose(s10[:n], s4, atol=1e-6)
    kp10b, s10b = det.detect(rgb)  # CPU run-to-run equality
    assert np.array_equal(kp10, kp10b) and np.array_equal(s10, s10b)
    assert (s10 > 0).all()
    if which == "dad":  # ALIKED keeps the model's rank order (its reported scores are not monotone)
        assert (np.diff(s10) <= 0).all()
    h, w = rgb.shape[:2]
    assert kp10.min() >= 0 and kp10[:, 0].max() <= w and kp10[:, 1].max() <= h


@pytest.mark.slow
def test_score_filter_drops_zero_probability_padding(dad):
    rng = np.random.default_rng(0)
    import cv2

    img = cv2.GaussianBlur(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), (0, 0), 6)
    old = dad.model.resize
    dad.model.resize = 32  # 32x32 score map: at most 24x24 points survive the 4 px border, the rest is padding
    try:
        kp, sc = dad.detect(img, n_max=1000)
    finally:
        dad.model.resize = old
    assert 0 < len(kp) < 1000
    assert (sc > 0).all() and np.isfinite(kp).all()


@pytest.mark.slow
def test_describe_frame_equivalence(torch_env, rgb):
    import torch
    from flexglue.utils import ops

    matcher = F.load_flexglue(FG_W, "cpu", "float16")
    h, w = rgb.shape[:2]
    kp = torch.tensor(np.random.default_rng(1).uniform([0, 0], [w, h], (500, 2)), dtype=torch.float32)[None]
    a = F.describe(matcher, rgb, "native")
    b = F.describe(matcher, rgb, "area512")
    assert b["image_size"].flatten().tolist() == [float(w), float(h)]
    assert a["features"].shape == b["features"].shape == (1, 256, 64, 64)
    na = ops.normalize_keypoints(kp, a["image_size"])
    nb = ops.normalize_keypoints(kp, b["image_size"])
    assert torch.allclose(na, nb, atol=1e-6)
    # the two maps describe the same content (different resampling only)
    fa, fb = a["features"].flatten(2), b["features"].flatten(2)
    cos = torch.nn.functional.cosine_similarity(fa, fb, dim=1).mean().item()
    assert cos > 0.8, cos
    # storage round trip
    back = F.from_storage(F.to_storage(b["features"]), "cpu")
    assert back.dtype == torch.float32 and torch.allclose(back, b["features"], atol=5e-2)


@pytest.mark.slow
def test_extractor_outputs(torch_env, rgb):
    ex = F.Extractor(detector="dad", dad_weights=DAD_W, flexglue_weights=FG_W, n_max=2000, device="cpu")
    out = ex(rgb)
    assert out["kp"].shape[1] == 2 and out["kp"].dtype == np.float32 and len(out["kp"]) <= 2000
    assert out["desc"].dtype == np.float16 and out["desc"].shape == (256, 64, 64)
    assert out["glob"].dtype == np.float32 and abs(np.linalg.norm(out["glob"]) - 1) < 1e-4
    fp = ex.fingerprint_inputs()
    import json

    json.dumps(fp)
    assert fp["describe_input"] == "area512" and fp["flexglue_sha256"] and fp["rotation"] == 0


@pytest.mark.slow
def test_aliked_convention_pin(torch_env, aliked, dad):
    """Regression pin of the D7 result (docs/M4.md): scale consistency is exact, and the measured synthetic
    biases are stable. ALIKED carries a structure-dependent bias on synthetic X-corners that is NOT a corner/centre
    convention error (B = 0); it is pinned, not corrected."""
    import aliked_convention as ac

    rgb_x, truth = ac.synth_image("xcorner", 1024, 768, 100, 1.0)
    kp, _ = aliked.detect(rgb_x)
    ia, ib = ac.mutual_nn(truth, kp)
    med = np.median(kp[ib].astype(np.float64) - truth[ia], axis=0)
    assert len(ia) > 100
    assert abs(med[0] - (-1.157)) < 0.15 and abs(med[1] - (-0.316)) < 0.15, med
    # scale consistency: detections at 2048x1536 and at an exact 2x INTER_AREA half agree with x_full = 2 x_half
    import cv2

    full = cv2.resize(rgb_x, (2048, 1536), interpolation=cv2.INTER_AREA)
    for det in (aliked, dad):
        r = ac.test_b(det, [("synthetic", full)])
        assert abs(r["median_x"]) < 0.25 and abs(r["median_y"]) < 0.25, r
    # DaD control on bright blobs stays near 0
    rgb_b, truth_b = ac.synth_image("bright", 1024, 768, 100, 1.0)
    kpd, _ = dad.detect(rgb_b)
    ia, ib = ac.mutual_nn(truth_b, kpd)
    medd = np.median(kpd[ib].astype(np.float64) - truth_b[ia], axis=0)
    assert np.abs(medd).max() < 0.25, medd
