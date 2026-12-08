import threading
from pathlib import Path

import numpy as np
import pytest

from imc import cache
from imc.config import load_config
from imc.folders import read_rgb
from imc.matchset import validate
from imc.pipeline import prepare_all
from imc.workers import Chunk, StubExtractor, WorkerPool, count_cuda_devices, default_devices
from tests.worker_stubs import make_spec

STUB = "imc.workers:StubExtractor"
CRASH = "tests.worker_stubs:CrashStub"
KW = {"n_kp": 40, "glob_dim": 16, "desc_shape": (4, 8, 8)}


@pytest.fixture(scope="module")
def cfg():
    c = load_config("configs/default.yaml")
    c["pipeline"]["workers"]["chunk_images"] = 3
    c["pipeline"]["pairs"].update(match_budget_s=100, pairs_per_s=1, derate=0.5, k_min=3)
    return c


@pytest.fixture()
def specs(tmp_path):
    return {"A": make_spec(tmp_path / "imgs", "A", 9, seed=1), "B": make_spec(tmp_path / "imgs", "B", 5, seed=2)}


def tree(root: Path):
    """Relative path -> content, npz decoded (zip headers carry timestamps), run-specific json dropped."""
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in ("manifest.json", "pairs.json"):
            continue
        rel = p.relative_to(root).as_posix()
        if p.suffix == ".npz":
            with np.load(p) as z:
                out[rel] = {k: z[k].tobytes() for k in z.files}
        else:
            out[rel] = p.read_bytes()
    return out


def crash_key(spec, idx):
    return StubExtractor.image_key(read_rgb(spec.image_dir / spec.images[idx]))


def test_stub_is_deterministic_and_valid():
    rgb = np.random.default_rng(0).integers(0, 255, (30, 50, 3), dtype=np.uint8)
    a, b = StubExtractor(n_kp=20, desc_shape=(2, 4, 4))(rgb), StubExtractor(n_kp=20, desc_shape=(2, 4, 4))(rgb)
    assert (a["kp"] == b["kp"]).all() and (a["desc"] == b["desc"]).all()
    assert a["kp"].dtype == np.float32 and (np.diff(a["scores"]) <= 0).all()
    assert a["kp"][:, 0].max() <= 50 and a["kp"][:, 1].max() <= 30 and a["desc"].dtype == np.float16
    assert abs(np.linalg.norm(a["glob"]) - 1) < 1e-5


def test_device_detection_does_not_need_torch():
    assert count_cuda_devices() >= 0 and len(default_devices()) >= 1


def test_two_workers_equal_one_worker_and_pipeline_outputs(tmp_path, specs, cfg):
    h1 = prepare_all(specs, cfg, STUB, KW, [None], cache_root=tmp_path / "c1")
    h2 = prepare_all(specs, cfg, STUB, KW, [None, None], cache_root=tmp_path / "c2")
    assert set(h1) == set(h2) == {"A", "B"}
    for d in specs:
        assert h1[d].folder.name == h2[d].folder.name              # same fingerprint
        t1, t2 = tree(h1[d].folder), tree(h2[d].folder)
        assert t1.keys() == t2.keys() and t1 == t2
        assert "pairs.npz" in t1 and any(k.startswith("desc/") for k in t1)
        fm = h1[d].to_folder_matches()
        validate(fm)
        assert fm.image_sizes and len(fm.keypoints) == len(specs[d].images)
        pl = h1[d].load_pairs()
        n = len(specs[d].images)
        assert (pl.i < pl.j).all() and len(pl) == n * (n - 1) // 2     # budget allows exhaustive here
        m = h1[d].manifest()
        assert m["status"] == ["ok"] * n and m["n_keypoints"] == [40] * n


def test_resume_skips_finished_images(tmp_path, specs, cfg):
    h = prepare_all(specs, cfg, STUB, KW, [None], cache_root=tmp_path / "c")
    f = h["A"].folder
    before = {p: p.stat().st_mtime_ns for p in (f / "kp").glob("*.npz")}
    (f / "kp" / "00004.npz").unlink()
    prepare_all(specs, cfg, STUB, KW, [None], cache_root=tmp_path / "c")
    after = {p: p.stat().st_mtime_ns for p in (f / "kp").glob("*.npz")}
    assert [p.name for p in after if before.get(p) != after[p]] == ["00004.npz"]


def test_fingerprint_change_uses_new_cache_dir(tmp_path, specs, cfg):
    h1 = prepare_all(specs, cfg, STUB, KW, [None], cache_root=tmp_path / "c")
    h2 = prepare_all(specs, cfg, STUB, {**KW, "n_kp": 41}, [None], cache_root=tmp_path / "c")
    assert h1["A"].folder != h2["A"].folder
    assert len(h2["A"].load_keypoints()[specs["A"].images[0]]) == 41


def test_killed_worker_chunk_is_requeued(tmp_path, specs, cfg):
    marker = tmp_path / "died.marker"
    kw = {**KW, "crash_key": crash_key(specs["A"], 4), "marker": str(marker), "mode": "once"}
    h = prepare_all(specs, cfg, CRASH, kw, [None, None], cache_root=tmp_path / "c")
    assert marker.exists()                                         # a worker really died
    for d in specs:
        assert h[d].manifest()["status"] == ["ok"] * len(specs[d].images)
        assert all(n == 40 for n in h[d].manifest()["n_keypoints"])
    ref = prepare_all(specs, cfg, STUB, KW, [None], cache_root=tmp_path / "ref")
    assert tree(h["A"].folder).keys() == tree(ref["A"].folder).keys()
    assert (cache.read_keypoint_file(h["A"].folder, 4)[0] == cache.read_keypoint_file(ref["A"].folder, 4)[0]).all()


def test_always_crashing_image_is_marked_failed_rest_done(tmp_path, specs, cfg):
    kw = {**KW, "crash_key": crash_key(specs["A"], 4), "mode": "always"}
    h = prepare_all(specs, cfg, CRASH, kw, [None, None], cache_root=tmp_path / "c")
    m = h["A"].manifest()
    assert m["status"][4] == "failed" and m["n_keypoints"][4] == 0
    assert [s for i, s in enumerate(m["status"]) if i != 4] == ["ok"] * 8
    assert h["B"].manifest()["status"] == ["ok"] * 5
    validate(h["A"].to_folder_matches())                           # 0 keypoints is still a valid entry
    assert not cache.is_done(h["A"].folder, 4)                     # a resumed run would retry it


def test_unreadable_image_marked_failed_without_killing_worker(tmp_path, specs, cfg):
    (specs["B"].image_dir / specs["B"].images[2]).write_bytes(b"garbage")
    h = prepare_all(specs, cfg, STUB, KW, [None], cache_root=tmp_path / "c")
    assert h["B"].manifest()["status"] == ["ok", "ok", "failed", "ok", "ok"]


def test_stop_event_stops_dispatch(tmp_path, specs):
    ev = threading.Event()
    ev.set()
    ch = Chunk("A", str(tmp_path / "c"), str(specs["A"].image_dir), [(0, specs["A"].images[0])])
    with WorkerPool(STUB, KW, [None]) as pool:
        pool.start()
        res, stopped = pool.extract([ch], ev)
    assert stopped and res == {}
