import numpy as np
import pytest

from imc import cache
from imc.matchset import validate
from imc.pairs import build_pairs
from tests.worker_stubs import make_spec


def test_fingerprint_changes_with_inputs_and_is_order_independent():
    a = cache.fingerprint({"x": 1, "y": [1, 2]})
    assert a == cache.fingerprint({"y": [1, 2], "x": 1}) and len(a) == 40
    assert a != cache.fingerprint({"x": 2, "y": [1, 2]})
    assert a != cache.fingerprint({"x": 1, "y": [1, 2], "z": 0})
    assert cache.fingerprint({"x": np.float32(1.5)}) == cache.fingerprint({"x": 1.5})


def test_fingerprint_depends_on_cache_version(monkeypatch):
    a = cache.fingerprint({"x": 1})
    monkeypatch.setattr(cache, "CACHE_VERSION", cache.CACHE_VERSION + 1)
    assert cache.fingerprint({"x": 1}) != a


def test_folder_dir(tmp_path):
    assert cache.folder_dir(tmp_path, "ds", "ab") == tmp_path / "ds" / "ab"


def test_image_round_trip_and_dtypes(tmp_path):
    f = tmp_path / "f"
    rng = np.random.default_rng(0)
    kp = (rng.random((50, 2)) * 100).astype(np.float32)
    sc = np.sort(rng.random(50).astype(np.float32))[::-1].copy()
    desc = rng.random((256, 64, 64)).astype(np.float16)
    g = rng.random(16).astype(np.float32)
    assert not cache.is_done(f, 3)
    cache.write_image(f, 3, {"kp": kp, "scores": sc, "desc": desc, "glob": g})
    assert cache.is_done(f, 3)
    k2, s2, failed = cache.read_keypoint_file(f, 3)
    assert k2.dtype == np.float32 and s2.dtype == np.float32 and not failed
    assert (k2 == kp).all() and (s2 == sc).all()
    d = cache.load_descriptor(f, 3)
    assert isinstance(d, np.memmap) and d.dtype == np.float16 and d.shape == (256, 64, 64) and (d == desc).all()
    del d                                                   # no live mmap before any overwrite (Windows)
    assert (cache.load_descriptors(f, [3], mmap=False)[0] == desc).all()
    assert (cache.load_globals(f, 5)[3] == g).all() and cache.load_globals(f, 5)[0] is None
    assert (f / "kp" / "00003.npz").is_file() and (f / "desc" / "00003.npy").is_file() and (f / "glob" / "00003.npy").is_file()


def test_writes_are_atomic_and_overwrite_cleanly(tmp_path):
    f = tmp_path / "f"
    for v in range(3):
        cache.write_keypoints(f, 0, np.full((4, 2), v, np.float32), np.ones(4, np.float32))
        cache.write_descriptors(f, 0, np.full((2, 2, 2), v, np.float32))
    assert (cache.read_keypoint_file(f, 0)[0] == 2).all()
    assert not list(f.rglob("*.tmp"))
    assert sorted(p.name for p in (f / "kp").iterdir()) == ["00000.npz"]
    assert sorted(p.name for p in (f / "desc").iterdir()) == ["00000.npy"]


def test_failed_write_leaves_no_partial_file(tmp_path):
    f = tmp_path / "f"
    with pytest.raises(ValueError):
        cache.write_keypoints(f, 0, np.zeros((3, 2), np.float32), np.zeros(2, np.float32))
    assert not cache.is_done(f, 0)
    assert not list(f.rglob("*.tmp"))


def test_failed_image_is_not_done_and_has_no_keypoints(tmp_path):
    cache.write_failed(tmp_path, 1)
    kp, sc, failed = cache.read_keypoint_file(tmp_path, 1)
    assert kp.shape == (0, 2) and sc.shape == (0,) and failed
    assert not cache.is_done(tmp_path, 1)


def test_pairs_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(12, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    pl = build_pairs(x @ x.T, k=3, k_min=3)
    cache.save_pairs(tmp_path, pl, {"k_star": 3})
    p2 = cache.load_pairs(tmp_path)
    for a in ("i", "j", "priority", "source", "sim"):
        assert (getattr(pl, a) == getattr(p2, a)).all() and getattr(pl, a).dtype == getattr(p2, a).dtype
    assert cache.load_pairs_meta(tmp_path)["k_star"] == 3


def test_to_folder_matches_validates_and_prefix(tmp_path):
    spec = make_spec(tmp_path / "imgs", "ds", 4, (64, 48))
    f = tmp_path / "cache"
    rng = np.random.default_rng(0)
    for i, nm in enumerate(spec.images):
        kp = (rng.random((30 + i, 2)) * [64, 48]).astype(np.float32)
        cache.write_image(f, i, {"kp": kp, "scores": np.linspace(1, 0.1, len(kp)).astype(np.float32), "desc": None, "glob": None})
    cache.write_manifest(f, {"dataset": "ds", "image_dir": str(spec.image_dir), "images": spec.images,
                             "sizes": {k: list(v) for k, v in spec.sizes.items()}})
    fm = cache.to_folder_matches(f)
    validate(fm)
    assert fm.pairs == {} and fm.image_sizes[spec.images[0]] == (64, 48)
    assert [len(fm.keypoints[n]) for n in spec.images] == [30, 31, 32, 33]
    pre = cache.load_keypoints(f, n=10)
    full = cache.load_keypoints(f)
    for n in spec.images:
        assert (pre[n] == full[n][:10]).all() and pre[n].dtype == np.float32
