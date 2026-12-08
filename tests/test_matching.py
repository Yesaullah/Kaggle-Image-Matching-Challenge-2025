import threading

import numpy as np
import pytest

from imc import cache, matching
from imc.config import load_config
from imc.matchset import validate
from imc.pipeline import prepare_all
from tests.worker_stubs import make_spec

EX = "imc.workers:StubExtractor"
KW = {"n_kp": 60, "glob_dim": 16, "desc_shape": (4, 8, 8)}


@pytest.fixture()
def cfg():
    c = load_config("configs/default.yaml")
    c["pipeline"]["workers"].update(chunk_images=3, chunk_pairs=4)
    c["pipeline"]["pairs"].update(match_budget_s=100, pairs_per_s=1, derate=0.5, k_min=3)
    c["pipeline"]["n_cheap"] = 40
    return c


@pytest.fixture()
def handles(tmp_path, cfg):
    specs = {"A": make_spec(tmp_path / "imgs", "A", 9, seed=1), "B": make_spec(tmp_path / "imgs", "B", 5, seed=2)}
    return prepare_all(specs, cfg, EX, KW, devices=[None, None], cache_root=tmp_path / "cache")


def run(handles, cfg, **kw):
    return matching.match_all(handles, cfg, backend="stub", devices=[None, None], **kw)


def test_end_to_end_validates(handles, cfg):
    summ = run(handles, cfg)
    assert summ["chunks_run"] > 2 and not summ["stopped"]
    for d, h in handles.items():
        s = matching.load_store(h.folder)
        assert (s["status"] == matching.OK).all() and np.isfinite(s["covis"]).all()
        fm = matching.assemble(h.folder)
        validate(fm)
        assert len(fm.pairs) == len(s["i"])
        for (a, b), pm in fm.pairs.items():
            assert a < b and pm.idx.dtype == np.uint32 and pm.pair_score is not None
            assert pm.idx[:, 0].max() < len(fm.keypoints[a]) and len(fm.keypoints[a]) == 40   # n_cheap prefix


def test_prefix_indices_valid_for_full_keypoints(handles, cfg):
    run(handles, cfg)
    h = handles["A"]
    small, full = matching.assemble(h.folder), matching.assemble(h.folder, n_kp=60)
    validate(full)
    k = next(iter(small.pairs))
    assert np.array_equal(small.pairs[k].idx, full.pairs[k].idx)
    assert np.array_equal(full.keypoints[k[0]][:40], small.keypoints[k[0]])


def test_post_filters(handles, cfg):
    run(handles, cfg)
    h = handles["A"]
    s = matching.load_store(h.folder)
    allp = matching.assemble(h.folder, store=s)
    half = matching.assemble(h.folder, min_covisibility=0.5, store=s)
    assert len(half.pairs) == int((s["covis"] >= 0.5).sum()) < len(allp.pairs)
    scored = matching.assemble(h.folder, min_score=0.5, min_matches=0, store=s)
    assert all((pm.score >= 0.5).all() for pm in scored.pairs.values())
    assert sum(len(pm.idx) for pm in scored.pairs.values()) < sum(len(pm.idx) for pm in allp.pairs.values())


def test_resume_skips_done_chunks(handles, cfg):
    run(handles, cfg)
    again = run(handles, cfg)
    assert again["chunks_run"] == 0
    f = handles["A"].folder
    victim = sorted(matching.shard_dir(f, "main").glob("*.npz"))[0]
    victim.unlink()
    assert run(handles, cfg)["chunks_run"] == 1
    assert (matching.load_store(f)["status"] == matching.OK).all()


def test_stop_event_keeps_partial_and_resumes(handles, cfg):
    ev = threading.Event()
    ev.set()
    summ = run(handles, cfg, stop_event=ev)
    assert summ["stopped"]
    s = matching.load_store(handles["A"].folder)
    assert (s["status"] == matching.MISSING).all()
    assert len(matching.assemble(handles["A"].folder).pairs) == 0
    run(handles, cfg)
    assert (matching.load_store(handles["A"].folder)["status"] == matching.OK).all()


def test_chunks_best_priority_first(handles):
    chunks, total = matching.plan_chunks(handles, "main", 4)
    first = [cache.load_pairs(c.folder).priority[c.items[0][0]] for c in chunks]
    assert first == sorted(first, reverse=True) and total == sum(len(h.load_pairs()) for h in handles.values())


def test_worker_crash_isolated_to_pair(handles, cfg, tmp_path):
    marker = tmp_path / "crashed"
    pl = handles["A"].load_pairs()
    pair = (int(pl.i[2]), int(pl.j[2]))
    summ = run(handles, cfg, backend_kwargs={"max_matches": 10}, engine_factory="tests.worker_stubs:make_crash_engine") \
        if False else None
    from imc.workers import WorkerPool  # noqa: F401
    kw = {"backend": "stub", "n_cheap": 40, "tag": "main", "crash_pair": pair, "marker": str(marker), "mode": "once"}
    chunks, _ = matching.plan_chunks(handles, "main", 4)
    with WorkerPool("tests.worker_stubs:make_crash_engine", kw, [None, None]) as pool:
        pool.start()
        res, _ = pool.extract(chunks, None, matching.MatchJob("main"))
    assert marker.exists()
    matching.consolidate(handles["A"].folder, n_cheap=40)
    assert (matching.load_store(handles["A"].folder)["status"] == matching.OK).all()   # once: retried single pair succeeds


def test_crash_twice_marks_pair_failed(handles, cfg, tmp_path):
    from imc.workers import WorkerPool
    pl = handles["A"].load_pairs()
    pair = (int(pl.i[2]), int(pl.j[2]))
    kw = {"backend": "stub", "n_cheap": 40, "tag": "main", "crash_pair": pair, "marker": "", "mode": "always"}
    chunks, _ = matching.plan_chunks({"A": handles["A"]}, "main", 4)
    with WorkerPool("tests.worker_stubs:make_crash_engine", kw, [None, None]) as pool:
        pool.start()
        pool.extract(chunks, None, matching.MatchJob("main"))
    matching.consolidate(handles["A"].folder, n_cheap=40)
    s = matching.load_store(handles["A"].folder)
    assert (s["status"] == matching.FAILED).sum() == 1 and s["status"][2] == matching.FAILED
    validate(matching.assemble(handles["A"].folder))


def test_zero_keypoint_pair_and_swap(tmp_path):
    be = matching.StubBackend()
    out = be.match(np.zeros((0, 2), np.float32), np.ones((5, 2), np.float32))
    assert len(out["idx"]) == 0 and out["covis"] == 0.0


def test_uint16_guard():
    with pytest.raises(ValueError):
        matching.make_engine("stub", n_cheap=70000)


def test_stats_and_arms(handles, cfg):
    import pandas as pd
    from imc import match_stats as ms
    run(handles, cfg)
    run(handles, cfg, tag="es")
    h = handles["A"]
    names = h.manifest()["images"]
    df = pd.DataFrame({"dataset": "A", "image": names, "scene": ["s1"] * 4 + ["s2"] * 4 + ["outliers"]})
    s = matching.load_store(h.folder)
    scenes = ms.scene_labels(df, "A", names)
    cls = ms.pair_classes(s["i"], s["j"], scenes)
    assert set(np.unique(cls)) <= {ms.SAME, ms.DIFF, ms.OUTLIER}
    grid = ms.threshold_grid(s["covis"], s["count"], cls, s["status"])
    assert grid[0]["rejected_share"] == 0.0 and grid[-1]["rejected_share"] >= grid[1]["rejected_share"]
    assert ms.folder_summary(s, cls)["ok"] == len(s["i"])
    assert sum(sum(ms.covis_hist(s["covis"], cls, s["status"])[k]) for k in ("same", "diff", "outlier")) == len(s["i"])
    cmp = ms.compare_arms(s, matching.load_store(h.folder, "es"), cls)
    assert cmp["pairs"] == len(s["i"]) and cmp["decision_agreement"] == 1.0   # stub: identical results
    assert ms.pack_globals(handles, h.folder / "g.npz") == 14
