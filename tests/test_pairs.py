import time

import numpy as np
import pytest

from imc.pairs import EXHAUSTIVE, KNN, TWOHOP, build_pairs, p_max_from_cfg, solve_budget
from imc.retrieval import cosine_sim, gem_pool


def sim_of(n, d=32, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return cosine_sim(x)


def check_valid(pl, n):
    assert (pl.i < pl.j).all() and (pl.j < n).all()
    assert len(set(zip(pl.i.tolist(), pl.j.tolist()))) == len(pl)
    assert (np.diff(pl.priority) <= 0).all()
    assert pl.i.dtype == pl.j.dtype == np.uint32 and pl.priority.dtype == pl.sim.dtype == np.float32
    assert pl.source.dtype == np.uint8


def test_solver_respects_budget_and_is_maximal():
    sims = {"a": sim_of(80, seed=1), "b": sim_of(60, seed=2), "c": sim_of(30, seed=3)}
    k, pls, info = solve_budget(sims, p_max=1200, k_min=5, twohop_frac=0.1)
    assert info["total"] == sum(len(p) for p in pls.values()) <= 1200 and not info["overrun"]
    for d, p in pls.items():
        check_valid(p, len(sims[d]))
    # k + 1 (forced via k_min) no longer fits the budget
    _, _, over = solve_budget(sims, p_max=1200, k_min=k + 1, twohop_frac=0.1)
    assert over["overrun"]


def test_exhaustive_when_budget_allows():
    sims = {"a": sim_of(20), "b": sim_of(10, seed=4)}
    k, pls, info = solve_budget(sims, p_max=10_000, k_min=5)
    assert len(pls["a"]) == 190 and len(pls["b"]) == 45
    assert info["exhaustive"] == ["a", "b"]
    assert (pls["a"].source == EXHAUSTIVE).all()


def test_small_folder_exhaustive_large_not():
    sims = {"small": sim_of(15), "big": sim_of(120, seed=5)}
    k, pls, info = solve_budget(sims, p_max=2000, k_min=10)
    assert info["exhaustive"] == ["small"]
    assert len(pls["small"]) == 105 and len(pls["big"]) < 120 * 119 // 2
    assert set(np.unique(pls["big"].source)) <= {KNN, TWOHOP}


def test_overrun_at_k_min_is_kept_and_reported():
    k, pls, info = solve_budget({"a": sim_of(100)}, p_max=50, k_min=10)
    assert k == 10 and info["overrun"] and info["total"] > 50 and len(pls["a"]) == info["total"]


def test_determinism():
    sims = {"a": sim_of(90, seed=7), "b": sim_of(50, seed=8)}
    r1 = solve_budget(sims, 1500, 8)
    r2 = solve_budget(sims, 1500, 8)
    assert r1[0] == r2[0]
    for d in sims:
        for a in ("i", "j", "priority", "source", "sim"):
            assert getattr(r1[1][d], a).tobytes() == getattr(r2[1][d], a).tobytes()


@pytest.mark.parametrize("n,expected", [(0, 0), (1, 0), (2, 1)])
def test_tiny_folders(n, expected):
    s = np.zeros((n, n), np.float32)
    k, pls, info = solve_budget({"a": s}, 100, 20)
    assert len(pls["a"]) == expected
    check_valid(pls["a"], n)
    assert len(build_pairs(s, 3, 3)) == expected


def test_big_folder_1300_runs_fast():
    sim = sim_of(1300, d=64, seed=9)
    t = time.time()
    k, pls, info = solve_budget({"a": sim}, 55_000, 20)
    assert time.time() - t < 60
    assert info["total"] <= 55_000 and k >= 20
    check_valid(pls["a"], 1300)
    assert set(np.unique(pls["a"].source)) <= {KNN, TWOHOP}


def test_constant_zero_descriptors():
    sim = cosine_sim(np.zeros((40, 8), np.float32))
    assert np.isfinite(sim).all() and (sim == 0).all()
    k, pls, info = solve_budget({"a": sim}, 300, 5)
    check_valid(pls["a"], 40)
    assert info["total"] <= 300
    k2, pls2, _ = solve_budget({"a": sim}, 300, 5)
    assert (pls["a"].i == pls2["a"].i).all() and (pls["a"].j == pls2["a"].j).all()


def test_duplicate_descriptors():
    x = np.random.default_rng(0).normal(size=(10, 16)).astype(np.float32)
    x = np.concatenate([x, x[:5], x[:5]])           # images 10..19 are exact copies
    sim = cosine_sim(x)
    pl = build_pairs(sim, 3, 3)
    check_valid(pl, len(x))
    pairs = set(zip(pl.i.tolist(), pl.j.tolist()))
    assert (0, 10) in pairs and (0, 15) in pairs     # duplicates of image 0 are neighbours
    pl2 = build_pairs(sim, 3, 3)
    assert pl.i.tobytes() == pl2.i.tobytes() and pl.j.tobytes() == pl2.j.tobytes()


def test_twohop_added_and_capped():
    sim = sim_of(100, seed=11)
    pl = build_pairs(sim, 5, 5, twohop_frac=0.1)
    nk, nt = int((pl.source == KNN).sum()), int((pl.source == TWOHOP).sum())
    assert 0 < nt <= int(np.ceil(0.1 * nk))
    assert (build_pairs(sim, 5, 5, twohop_frac=0.0).source == KNN).all()


def test_priority_is_similarity():
    sim = sim_of(30)
    pl = build_pairs(sim, 4, 4)
    assert np.allclose(pl.priority, sim[pl.i, pl.j]) and np.array_equal(pl.priority, pl.sim)


def test_p_max_from_cfg():
    cfg = {"pipeline": {"pairs": {"match_budget_s": 9000, "pairs_per_s": 7.7, "derate": 0.8}}}
    assert p_max_from_cfg(cfg) == 55440
    assert p_max_from_cfg(cfg["pipeline"]) == 55440


def test_gem_pool_and_cosine():
    rng = np.random.default_rng(0)
    v = gem_pool(rng.random((16, 4, 4)))
    assert v.shape == (16,) and v.dtype == np.float32 and abs(np.linalg.norm(v) - 1) < 1e-5
    z = gem_pool(np.zeros((16, 4, 4)))
    assert np.isfinite(z).all() and abs(np.linalg.norm(z) - 1) < 1e-5
    assert np.isfinite(gem_pool(-np.ones((4, 2, 2)))).all()
    s = cosine_sim(np.array([[1, 0], [1, 0], [0, 1], [0, 0]], np.float32))
    assert s[0, 1] == pytest.approx(1) and s[0, 2] == pytest.approx(0) and (s[3] == 0).all()


@pytest.mark.parametrize("n,p_max", [(12, 10_000), (80, 400)])
def test_excluded_images_get_no_pairs(n, p_max):
    sims = {"a": sim_of(n, seed=21), "b": sim_of(30, seed=22)}
    k, pls, info = solve_budget(sims, p_max, k_min=4, exclude={"a": [3, n - 1]})
    pa = pls["a"]
    assert len(pa) > 0 and not ({3, n - 1} & (set(pa.i.tolist()) | set(pa.j.tolist())))
    check_valid(pa, n)
    if n == 12:
        assert len(pa) == 10 * 9 // 2 and "a" in info["exhaustive"]      # exhaustive over valid images only
    assert info["total"] == sum(len(p) for p in pls.values()) <= p_max or info["overrun"]
    if n == 80:
        assert not info["overrun"]
