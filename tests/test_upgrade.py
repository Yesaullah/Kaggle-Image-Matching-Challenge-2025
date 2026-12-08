"""M11 upgrade pass: ranking, merged assembly, runner scheduling with stubs, and one run through the real worker pool."""
import csv
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from imc import cache, matching
from imc import upgrade as upg
from imc import workers as workers_mod
from imc.colmap_bridge import FolderResult
from imc.config import load_config
from imc.guard import Deadline
from imc.matchset import validate
from imc.pairs import PairList
from imc.pipeline import prepare_all
from imc.runner import RunConfig, run_pipeline
from imc.safe_csv import SafeSubmission
from imc.submission import validate_submission
from tests.test_runner import common, deadline, fast_rc, run
from tests.worker_stubs import make_spec

needs_sample = pytest.mark.skipif(not Path("data/sample_submission.csv").exists(),
                                  reason="needs data/sample_submission.csv")

UP = dict(enabled=True, pairs_per_s=1e6, est_per_image_s=0.0, per_image_s=0.0, map_floor_s=0.5, margin_s=0.0,
          est_cheap_s_per_image=0.0)


# ---------------------------------------------------------------- ranking

def toy_store(pairs, counts, status=None, covis=None) -> dict:
    n = len(pairs)
    return {"i": np.array([p[0] for p in pairs], np.uint32), "j": np.array([p[1] for p in pairs], np.uint32),
            "count": np.array(counts, np.int64),
            "status": np.array(status if status is not None else [matching.OK] * n, np.uint8),
            "covis": np.array(covis if covis is not None else [1.0] * n, np.float32)}


def test_kept_pairs_filters_status_covis_and_count():
    s = toy_store([(0, 1)] * 6, [3, 3, 3, 0, 3, 3],
                  status=[matching.OK, matching.MISSING, matching.FAILED, matching.OK, matching.OK, matching.OK],
                  covis=[0.9, 0.9, 0.9, 0.9, 0.5, np.nan])
    assert upg.kept_pairs(s, 0.7).tolist() == [0]
    assert upg.kept_pairs(s, 0.5).tolist() == [0, 4]


def test_rank_pairs_weak_image_and_matches():
    s = toy_store([(0, 1), (0, 2), (2, 3), (1, 3)], [10, 5, 1, 5])
    ids = np.arange(4)
    assert upg.image_match_counts(s, ids).tolist() == [15, 15, 6, 6]
    # weaker image strength 15, 6, 6, 6 -> the three weak pairs first, by own count then id
    assert upg.rank_pairs(s, ids, "weak_image").tolist() == [1, 3, 2, 0]
    assert upg.rank_pairs(s, ids, "matches").tolist() == [0, 1, 3, 2]
    assert upg.rank_pairs(s, ids[::-1], "weak_image").tolist() == [1, 3, 2, 0]      # input order does not matter
    assert upg.rank_pairs(s, np.zeros(0, np.int64)).tolist() == []
    with pytest.raises(ValueError):
        upg.rank_pairs(s, ids, "nope")


# ---------------------------------------------------------------- stores on disk

NAMES = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def rec(p, idx, covis=0.9, status=matching.OK):
    idx = np.asarray(idx, np.int64).reshape(-1, 2)
    return {"pair": p, "status": status, "idx": idx, "score": np.linspace(0.5, 1.0, len(idx)).astype(np.float32),
            "covis": covis, "stop_layer": 1, "sec": 0.0}


def write_folder(folder: Path, base, up=None, names=NAMES, n_kp=20, n_cheap=8, pairs=PAIRS):
    folder.mkdir(parents=True, exist_ok=True)
    cache.write_manifest(folder, {"dataset": "D", "image_dir": str(folder), "images": names,
                                  "sizes": {n: [100, 100] for n in names}})
    for k in range(len(names)):
        (folder / names[k]).touch()                                    # validate() wants the files to exist
        kp = np.stack([np.arange(n_kp) + k, np.arange(n_kp)], 1).astype(np.float32)
        cache.write_image(folder, k, {"kp": kp, "scores": np.linspace(1.0, 0.1, n_kp).astype(np.float32)})
    n = len(pairs)
    cache.save_pairs(folder, PairList(np.array([p[0] for p in pairs], np.uint32), np.array([p[1] for p in pairs], np.uint32),
                                      np.linspace(1.0, 0.1, n).astype(np.float32), np.zeros(n, np.uint8),
                                      np.zeros(n, np.float32)))
    matching.write_shard(folder, "main", "c0000000", base)
    matching.consolidate(folder, "main", n_cheap=n_cheap)
    if up is not None:
        matching.write_shard(folder, "k10", "c0000000", up)
        matching.consolidate(folder, "k10", n_cheap=n_kp)
    return folder


def base_recs():
    return [rec(0, [[0, 1], [2, 3]]), rec(1, [[1, 1]]), rec(2, [[2, 2]]), rec(3, [[3, 3]]),
            rec(4, [[4, 4]], covis=0.2),                       # below the threshold
            rec(5, np.zeros((0, 2)))]                          # no matches


def test_assemble_upgraded_merges_and_falls_back(tmp_path):
    up = [rec(0, [[15, 19], [9, 0], [1, 1]], covis=0.1),       # upgraded (its own covisibility is ignored)
          rec(1, np.zeros((0, 2), np.int64)),                  # no up matches -> base
          rec(2, np.zeros((0, 2)), status=matching.FAILED),    # failed -> base
          # pair 3 missing from the up store -> base
          rec(4, [[10, 10]], covis=0.99),                      # not a kept base pair: must not appear
          rec(5, [[11, 11]])]
    f = write_folder(tmp_path / "f", base_recs(), up)
    fm = upg.assemble_upgraded(f, "main", "k10", 0.7, n_kp=20)
    validate(fm)
    base = matching.assemble(f, "main", min_covisibility=0.7)
    assert set(fm.pairs) == set(base.pairs) == {("a.jpg", "b.jpg"), ("a.jpg", "c.jpg"), ("a.jpg", "d.jpg"),
                                                ("b.jpg", "c.jpg")}
    assert fm.pairs[("a.jpg", "b.jpg")].idx.tolist() == [[15, 19], [9, 0], [1, 1]]      # beyond the 8-keypoint base prefix
    assert fm.pairs[("a.jpg", "b.jpg")].pair_score == pytest.approx(0.9)
    for k in list(base.pairs):
        if k != ("a.jpg", "b.jpg"):
            assert np.array_equal(fm.pairs[k].idx, base.pairs[k].idx)
            assert np.array_equal(fm.pairs[k].score, base.pairs[k].score)
    for n in NAMES:
        assert len(fm.keypoints[n]) == 20 and np.array_equal(fm.keypoints[n][:8], base.keypoints[n])
    # a higher min_matches pushes short up results back to base
    strict = upg.assemble_upgraded(f, "main", "k10", 0.7, n_kp=20, min_matches=4)
    assert strict.pairs[("a.jpg", "b.jpg")].idx.tolist() == [[0, 1], [2, 3]]
    cut = upg.assemble_upgraded(f, "main", "k10", 0.7, n_kp=20, min_matches=0)          # 0 behaves like 1
    assert cut.pairs[("a.jpg", "c.jpg")].idx.tolist() == [[1, 1]]


def test_assemble_upgraded_without_up_store_and_errors(tmp_path):
    f = write_folder(tmp_path / "f", base_recs())
    fm = upg.assemble_upgraded(f, "main", "k10", 0.7, n_kp=20)
    base = matching.assemble(f, "main", min_covisibility=0.7)
    assert set(fm.pairs) == set(base.pairs) and len(fm.keypoints["a.jpg"]) == 20
    assert all(np.array_equal(fm.pairs[k].idx, base.pairs[k].idx) for k in base.pairs)
    with pytest.raises(ValueError):
        upg.assemble_upgraded(f, "main", "k10", 0.7, n_kp=4)            # smaller than the base prefix
    matching.write_shard(f, "k10", "c0000000", [rec(0, [[1, 1]])])
    matching.consolidate(f, "k10", n_cheap=20)
    cache.save_pairs(f, PairList(*[np.zeros(2, t) for t in (np.uint32, np.uint32, np.float32, np.uint8, np.float32)]))
    matching.consolidate(f, "other", n_cheap=20)                         # a store over a different pair list
    with pytest.raises(ValueError):
        upg.assemble_upgraded(f, "main", "other", 0.7, n_kp=20)


def test_assemble_upgraded_swaps_columns_like_assemble(tmp_path):
    names = ["b.jpg", "a.jpg"]                                          # index order disagrees with name order
    f = write_folder(tmp_path / "f", [rec(0, [[1, 2]])], [rec(0, [[10, 12], [3, 4]])], names=names, pairs=[(0, 1)])
    base = matching.assemble(f, "main")
    assert base.pairs[("a.jpg", "b.jpg")].idx.tolist() == [[2, 1]]
    fm = upg.assemble_upgraded(f, "main", "k10", 0.7, n_kp=20)
    assert fm.pairs[("a.jpg", "b.jpg")].idx.tolist() == [[12, 10], [4, 3]]


def test_select_pairs_threshold_and_frac(tmp_path):
    f = write_folder(tmp_path / "f", base_recs())
    full = upg.select_pairs(f, "main", 0.7)
    assert sorted(full.tolist()) == [0, 1, 2, 3]
    assert upg.select_pairs(f, "main", 0.7, frac=0.5).tolist() == full[:2].tolist()
    assert upg.select_pairs(f, "main", 0.7, frac=0.51).tolist() == full[:3].tolist()    # ceil
    assert len(upg.select_pairs(f, "main", 0.7, frac=0.0)) == 0
    assert len(upg.select_pairs(f, "main", 0.0)) == 5
    assert upg.select_pairs(f, "main", 0.7, rule="matches")[0] == 0


# ---------------------------------------------------------------- config

def test_config_defaults_off_and_override_merges():
    cfg = load_config("configs/default.yaml")
    assert cfg["upgrade"] == upg.DEFAULTS and cfg["upgrade"]["enabled"] is False
    assert cfg["upgrade"]["tag"] != cfg["matching"]["tag"]
    assert RunConfig.from_cfg(cfg).upgrade_cfg() == upg.DEFAULTS
    assert RunConfig.from_cfg({}).upgrade_cfg() == upg.DEFAULTS
    rc = RunConfig.from_cfg({"upgrade": {"enabled": False, "frac": 0.5}}, upgrade={"enabled": True})
    assert rc.upgrade_cfg()["enabled"] is True and rc.upgrade_cfg()["frac"] == 0.5
    assert RunConfig.from_cfg(cfg, upgrade={"margin_s": 1}).upgrade_cfg()["n_kp"] == 10000


# ---------------------------------------------------------------- runner with stubs

class Matcher:
    """Stub upgrade matcher: records its calls; `behaviour[dataset]` = "fail" | "empty" | "wait" (until stopped)."""

    def __init__(self, behaviour=None):
        self.behaviour, self.calls, self.closed = behaviour or {}, [], 0

    def __call__(self, handle, pair_ids, stop_event, pool_ref):
        self.calls.append(handle.dataset)
        beh = self.behaviour.get(handle.dataset)
        if beh == "fail":
            raise RuntimeError("stub matcher failure")
        if beh == "wait":
            assert stop_event.wait(30)
            return {"pairs_matched": 2, "stopped": True}
        return {"pairs_matched": 0 if beh == "empty" else len(pair_ids), "stopped": False}

    def close(self):
        self.closed += 1


def setup(tmp_path, cheap_n=3, up_n=None, up_beh=None, strength=None, **kw):
    """Cheap maps register `cheap_n` images per folder, remaps `up_n` (None: all)."""
    sample, handles, safe, names, args = common(tmp_path, **kw)
    calls, selected = [], []

    def map_fn(fm, workdir, deadline_s):
        is_up = Path(workdir).name.startswith("work_up_")
        calls.append((fm.dataset, is_up, bool(getattr(fm, "up", False))))
        if is_up and up_beh == "killed":
            return FolderResult("killed", message="stub killed")
        n = up_n if is_up else cheap_n
        reg = names(fm.dataset)[:n]
        return FolderResult("ok", [{m: (np.eye(3), np.array([0.1, 0.2, 0.3])) for m in reg}] if reg else [])

    def select(handle):
        selected.append(handle.dataset)
        return {"pair_ids": np.arange(5), "strength": (strength or {}).get(handle.dataset, 1.0)}

    args.update(map_fn=map_fn, upgrade_select_fn=select,
                upgrade_assemble_fn=lambda folder, mc: SimpleNamespace(dataset=folder, up=True))
    return SimpleNamespace(sample=sample, handles=handles, safe=safe, names=names, args=args, calls=calls,
                           selected=selected, ds=list(handles))


def go(s, tmp_path, dl=None, matcher=None, up=None, **rc_kw):
    matcher = matcher or Matcher()
    rc = fast_rc(upgrade={**UP, **(up or {})}, **rc_kw)
    res = run(s.handles, s.safe, tmp_path, dl or deadline(), rc=rc, upgrade_match_fn=matcher, **s.args)
    assert res["ok"] and validate_submission(s.safe.out_path, s.sample) == []
    return res, matcher


def events(res):
    return [e["event"] for e in res["report"]["events"]]


@needs_sample
def test_flag_off_is_unchanged(tmp_path):
    s = setup(tmp_path)
    m = Matcher()
    res = run(s.handles, s.safe, tmp_path, deadline(), rc=fast_rc(), upgrade_match_fn=m, **s.args)
    assert res["ok"] and "upgrade" not in res["report"] and "upgrade" not in res["report"]["phases"]
    assert not m.calls and not s.selected and not any(c[1] for c in s.calls)
    assert all(s.safe.registered(d) == 3 for d in s.ds)


@needs_sample
@pytest.mark.parametrize("slots", [1, 2])
def test_upgrade_replaces_rows_weakest_first(tmp_path, slots):
    s = setup(tmp_path, ready_fn=lambda h: False)
    s.args["upgrade_select_fn"] = lambda h: {"pair_ids": np.arange(5), "strength": {s.ds[0]: 3.0, s.ds[1]: 1.0,
                                                                                     s.ds[2]: 2.0}[h.dataset]}
    res, m = go(s, tmp_path, map_slots=slots)
    u = res["report"]["upgrade"]
    assert u["status"] == "done" and u["order"] == m.calls == [s.ds[1], s.ds[2], s.ds[0]] and m.closed == 1
    for d in s.ds:
        assert s.safe.registered(d) == len(s.names(d))
        f = u["folders"][d]
        assert f["decision"] == "admitted" and f["match_status"] == "ok" and f["map_status"] == "ok" and f["replaced"]
        assert f["registered_before"] == 3 and f["registered_after"] == len(s.names(d)) and f["selected_pairs"] == 5
        assert res["report"]["folders"][d]["registered"] == 3          # the cheap report is not overwritten
    assert all(c[1] == c[2] for c in s.calls)                          # remaps use the upgraded assembly
    assert all((s.safe.out_path.parent / f"work_up_{d}") != (s.safe.out_path.parent / f"work_{d}") for d in s.ds)
    if slots == 1:
        flags = [c[1] for c in s.calls]
        assert flags == [False] * 3 + [True] * 3                       # every cheap job before any remap


@needs_sample
def test_cheap_jobs_queued_before_remaps_when_cheap_mapping_is_slow(tmp_path):
    s = setup(tmp_path, ready_fn=lambda h: False)
    inner = s.args["map_fn"]

    def slow_map(fm, workdir, deadline_s):
        if not Path(workdir).name.startswith("work_up_"):
            time.sleep(0.3)
        return inner(fm, workdir, deadline_s)

    s.args["map_fn"] = slow_map
    res, _ = go(s, tmp_path, map_slots=1, map_floor_s=5.0)
    assert [c[1] for c in s.calls] == [False] * 3 + [True] * 3
    assert all(f["replaced"] for f in res["report"]["upgrade"]["folders"].values())


@needs_sample
def test_fewer_registrations_keeps_cheap(tmp_path):
    s = setup(tmp_path, cheap_n=6, up_n=5)
    res, _ = go(s, tmp_path)
    for d, f in res["report"]["upgrade"]["folders"].items():
        assert f["map_status"] == "ok" and f["replaced"] is False and s.safe.registered(d) == 6


@needs_sample
def test_min_registered_frac_allows_slightly_fewer(tmp_path):
    s = setup(tmp_path, cheap_n=8, up_n=6)
    res, _ = go(s, tmp_path, up={"min_registered_frac": 0.7})
    assert all(f["replaced"] for f in res["report"]["upgrade"]["folders"].values())
    assert all(s.safe.registered(d) == 6 for d in s.ds)


@needs_sample
@pytest.mark.parametrize("up_beh,up_n", [("killed", None), (None, 0)])
def test_unusable_remap_keeps_cheap(tmp_path, up_beh, up_n):
    s = setup(tmp_path, up_n=up_n, up_beh=up_beh)
    res, _ = go(s, tmp_path, up={"min_registered_frac": 0.0})
    assert all(s.safe.registered(d) == 3 for d in s.ds)
    assert not any(f["replaced"] for f in res["report"]["upgrade"]["folders"].values())


@needs_sample
def test_remap_assemble_error_keeps_cheap(tmp_path):
    s = setup(tmp_path)

    def boom(folder, mc):
        raise OSError("stub assemble failure")

    s.args["upgrade_assemble_fn"] = boom
    res, _ = go(s, tmp_path)
    assert all(f["map_status"] == "stage_error" for f in res["report"]["upgrade"]["folders"].values())
    assert all(s.safe.registered(d) == 3 for d in s.ds)


@needs_sample
def test_no_time_skips_every_folder(tmp_path):
    s = setup(tmp_path)
    res, m = go(s, tmp_path, up={"margin_s": 1000.0})
    u = res["report"]["upgrade"]
    assert u["status"] == "done" and not m.calls
    assert all(f["decision"] == "skipped_time" and f["estimate"]["need_s"] > f["estimate"]["left_s"]
               for f in u["folders"].values())
    assert all(s.safe.registered(d) == 3 for d in s.ds)


@needs_sample
def test_folder_that_does_not_fit_is_skipped_and_next_is_tried(tmp_path):
    s = setup(tmp_path)
    big, mid, small = s.ds[2], s.ds[1], s.ds[0]                          # 16, 12 and 8 images
    strength = {big: 1.0, mid: 2.0, small: 3.0}
    s.args["upgrade_select_fn"] = lambda h: {"pair_ids": np.arange(5), "strength": strength[h.dataset]}
    res, m = go(s, tmp_path, up={"est_per_image_s": 2.5})                # estimates 40 s, 30 s, 20 s; about 30 s left
    f = res["report"]["upgrade"]["folders"]
    assert [f[d]["estimate"]["remap_s"] for d in (small, mid, big)] == [20.0, 30.0, 40.0]
    assert m.calls == [small] and f[big]["decision"] == f[mid]["decision"] == "skipped_time"
    assert f[small]["replaced"] and s.safe.registered(small) == len(s.names(small))
    assert s.safe.registered(big) == 3


def record_remap_deadlines(s) -> dict:
    inner, deadlines = s.args["map_fn"], {}

    def map_fn(fm, workdir, deadline_s):
        if Path(workdir).name.startswith("work_up_"):
            deadlines[fm.dataset] = deadline_s
        return inner(fm, workdir, deadline_s)

    s.args["map_fn"] = map_fn
    return deadlines


@needs_sample
def test_admission_uses_the_estimate_and_not_the_cap(tmp_path):
    s = setup(tmp_path)
    deadlines = record_remap_deadlines(s)
    # a cap of 100 s per image would never fit in 30 s: only the estimate (0.5 s floor) decides admission
    res, m = go(s, tmp_path, up={"per_image_s": 100.0})
    f = res["report"]["upgrade"]["folders"]
    assert len(m.calls) == 3 and all(f[d]["replaced"] and f[d]["estimate"]["remap_s"] == 0.5 for d in s.ds)
    assert all(25 < deadlines[d] <= 30 for d in s.ds)                  # the cap is clipped to map_end


@needs_sample
def test_remap_kill_deadline_uses_the_cap(tmp_path):
    s = setup(tmp_path)
    deadlines = record_remap_deadlines(s)
    res, _ = go(s, tmp_path, up={"per_image_s": 1.0})                  # 8, 12 and 16 images, estimate stays 0.5 s
    assert [deadlines[d] for d in s.ds] == pytest.approx([8.0, 12.0, 16.0])
    assert [res["report"]["upgrade"]["folders"][d]["map_deadline_s"] for d in s.ds] == pytest.approx([8.0, 12.0, 16.0])


@needs_sample
def test_pending_remaps_are_charged_their_estimate(tmp_path):
    s = setup(tmp_path)
    inner, release = s.args["map_fn"], threading.Event()

    def map_fn(fm, workdir, deadline_s):
        if Path(workdir).name.startswith("work_up_"):
            release.wait(15)                                           # keep remaps pending while folders are admitted
        return inner(fm, workdir, deadline_s)

    class Releasing(Matcher):
        def __call__(self, handle, *a):
            out = super().__call__(handle, *a)
            if len(self.calls) == 3:
                release.set()
            return out

    s.args["map_fn"] = map_fn
    res, _ = go(s, tmp_path, matcher=Releasing(), map_slots=1, up={"est_per_image_s": 0.5, "per_image_s": 100.0})
    f = res["report"]["upgrade"]["folders"]
    pend = [f[d]["estimate"]["pending_map_s"] for d in s.ds]           # 8 and 12 images: estimates 4 s and 6 s
    assert pend[0] == 0 and 2.5 < pend[1] <= 4.0 and 8.0 < pend[2] <= 10.0, pend
    assert all(f[d]["replaced"] for d in s.ds)


@needs_sample
@pytest.mark.parametrize("up_beh", [None, "killed"])
def test_remap_work_dir_is_deleted_after_the_result_is_read(tmp_path, up_beh):
    s = setup(tmp_path, up_beh=up_beh)
    inner, seen = s.args["map_fn"], []

    def map_fn(fm, workdir, deadline_s):
        (Path(workdir) / "run").mkdir(parents=True, exist_ok=True)
        (Path(workdir) / "run" / "colmap.db").write_bytes(b"x")
        seen.append(Path(workdir))
        return inner(fm, workdir, deadline_s)

    s.args["map_fn"] = map_fn
    go(s, tmp_path)
    ups = [p for p in seen if p.name.startswith("work_up_")]
    assert len(ups) == 3 and not any(p.exists() for p in ups)
    assert len(seen) == 6 and all(p.exists() for p in seen if p not in ups)       # cheap work dirs are untouched


@needs_sample
def test_expired_cheap_end_dispatches_nothing(tmp_path):
    s = setup(tmp_path)
    res, m = go(s, tmp_path, dl=deadline(cheap=0.0))
    assert not m.calls and not s.selected
    assert all(f["decision"] == "skipped_cheap_end" for f in res["report"]["upgrade"]["folders"].values())


@needs_sample
def test_match_failure_keeps_cheap_and_continues(tmp_path):
    s = setup(tmp_path)
    res, m = go(s, tmp_path, matcher=Matcher({s.ds[0]: "fail", s.ds[1]: "empty"}))
    f = res["report"]["upgrade"]["folders"]
    assert sorted(m.calls) == sorted(s.ds)
    assert f[s.ds[0]]["match_status"] == "failed" and "stub matcher failure" in f[s.ds[0]]["message"]
    assert f[s.ds[1]]["map_status"] == "skipped_no_matches"
    assert s.safe.registered(s.ds[0]) == s.safe.registered(s.ds[1]) == 3
    assert f[s.ds[2]]["replaced"] and s.safe.registered(s.ds[2]) == len(s.names(s.ds[2]))
    assert not any(c[1] and c[0] in s.ds[:2] for c in s.calls)


@needs_sample
def test_dead_matcher_ends_the_phase(tmp_path):
    s = setup(tmp_path)

    class Dead(Matcher):
        def __call__(self, *a):
            self.dead = True
            return super().__call__(*a)

    res, m = go(s, tmp_path, matcher=Dead({d: "fail" for d in s.ds}))
    u = res["report"]["upgrade"]
    assert len(m.calls) == 1 and u["reason"].startswith("ended_at:") and m.closed == 1
    assert sorted(f["decision"] for f in u["folders"].values()) == ["admitted", "not_reached", "not_reached"]


@needs_sample
def test_select_failure_skips_only_that_folder(tmp_path):
    s = setup(tmp_path)
    inner = s.args["upgrade_select_fn"]

    def select(h):
        if h.dataset == s.ds[0]:
            raise KeyError("no store")
        if h.dataset == s.ds[1]:
            return {"pair_ids": np.zeros(0, np.int64), "strength": 0.0}
        return inner(h)

    s.args["upgrade_select_fn"] = select
    res, m = go(s, tmp_path)
    f = res["report"]["upgrade"]["folders"]
    assert [f[d]["decision"] for d in s.ds] == ["select_failed", "no_pairs", "admitted"] and m.calls == [s.ds[2]]


@needs_sample
def test_partial_upgrade_is_remapped_when_time_allows(tmp_path):
    s = setup(tmp_path)
    res, m = go(s, tmp_path, dl=deadline(cheap=1.0), matcher=Matcher({d: "wait" for d in s.ds}))
    u = res["report"]["upgrade"]
    first = u["order"][0]
    assert m.calls == [first] and "upgrade_stop" in events(res)
    assert u["folders"][first]["match_status"] == "stopped" and u["folders"][first]["replaced"]
    assert all(u["folders"][d]["decision"] == "skipped_cheap_end" for d in u["order"][1:])


@needs_sample
def test_stopped_upgrade_without_remap_time_is_not_remapped(tmp_path):
    s = setup(tmp_path)
    dl = deadline(cheap=1.5, map_end=1.8, final=10.0, hard=20.0)
    res, m = go(s, tmp_path, dl=dl, matcher=Matcher({d: "wait" for d in s.ds}))
    u = res["report"]["upgrade"]
    first = u["order"][0]
    assert u["folders"][first]["map_status"] == "skipped_time"          # stop_at = map_end - remap time
    assert not any(c[1] for c in s.calls) and all(s.safe.registered(d) == 3 for d in s.ds)


@needs_sample
def test_stuck_upgrade_matcher_is_abandoned_and_run_finishes(tmp_path):
    s = setup(tmp_path)
    pool = SimpleNamespace(calls=[])
    pool.shutdown_now = lambda grace: pool.calls.append(grace)
    release = threading.Event()

    class Stuck(Matcher):
        def __call__(self, handle, pair_ids, stop_event, pool_ref):
            self.calls.append(handle.dataset)
            pool_ref["pool"] = pool
            release.wait(60)
            return {"pairs_matched": 5, "stopped": False}

    dl = deadline(cheap=0.5)
    try:
        res, m = go(s, tmp_path, dl=dl, matcher=Stuck(), grace_s=0.2)
    finally:
        release.set()
    assert time.time() - dl.start < 12
    u = res["report"]["upgrade"]
    first = u["order"][0]
    assert u["folders"][first]["match_status"] == "abandoned" and m.closed == 0
    assert pool.calls[0] == 0.2 and "upgrade_shutdown_now" in events(res) and "upgrade_match_abandoned" in events(res)
    assert not any(c[1] for c in s.calls) and all(s.safe.registered(d) == 3 for d in s.ds)


@needs_sample
@pytest.mark.parametrize("info,reason", [({"stopped": True}, "match_stopped"), (None, "match_failed")])
def test_phase_skipped_when_first_match_stopped_or_failed(tmp_path, info, reason):
    def match_fn(hs, stop, pool_ref):
        if info is None:
            raise RuntimeError("stub phase-1 failure")
        return info

    s = setup(tmp_path, match_fn=match_fn)
    res, m = go(s, tmp_path)
    u = res["report"]["upgrade"]
    assert u["status"] == "skipped" and u["reason"] == reason and not m.calls and not s.selected
    assert all(s.safe.registered(d) == 3 for d in s.ds) and not any(c[1] for c in s.calls)


@needs_sample
def test_tag_collision_skips_phase(tmp_path):
    s = setup(tmp_path)
    res, m = go(s, tmp_path, up={"tag": "main"})
    assert res["report"]["upgrade"]["reason"] == "tag_collision" and not m.calls


@needs_sample
def test_hung_remap_is_abandoned_at_map_end(tmp_path):
    s = setup(tmp_path)
    inner, release = s.args["map_fn"], threading.Event()

    def map_fn(fm, workdir, deadline_s):
        if Path(workdir).name.startswith("work_up_"):
            release.wait(60)
        return inner(fm, workdir, deadline_s)

    s.args["map_fn"] = map_fn
    dl = deadline(cheap=2.0, map_end=3.0, final=8.0, hard=12.0)
    try:
        res, _ = go(s, tmp_path, dl=dl, map_slots=1, map_wait_grace_s=0.5, join_s=0.5)
        assert time.time() < dl.final_write_at
    finally:
        release.set()
    assert "map_abandoned" in events(res)
    st = sorted(f.get("map_status") for f in res["report"]["upgrade"]["folders"].values())
    assert st == ["abandoned", "not_started", "not_started"]
    assert all(s.safe.registered(d) == 3 for d in s.ds)


# ---------------------------------------------------------------- real worker pool, StubBackend

def test_default_upgrade_functions_through_the_real_pool(tmp_path, monkeypatch):
    cfg = load_config("configs/default.yaml")
    cfg["pipeline"]["workers"].update(chunk_images=3, chunk_pairs=4)
    cfg["pipeline"]["pairs"].update(match_budget_s=100, pairs_per_s=1, derate=0.5, k_min=3)
    cfg["pipeline"]["n_cheap"] = 40
    specs = {"A": make_spec(tmp_path / "imgs", "A", 6, seed=1), "B": make_spec(tmp_path / "imgs", "B", 5, seed=2)}
    handles = prepare_all(specs, cfg, "imc.workers:StubExtractor", {"n_kp": 60, "glob_dim": 16, "desc_shape": (4, 8, 8)},
                          devices=[None], cache_root=tmp_path / "cache")
    sample = tmp_path / "sample.csv"
    with open(sample, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "dataset", "scene", "image", "rotation_matrix", "translation_vector"])
        for d, h in handles.items():
            for n in h.manifest()["images"]:
                w.writerow([f"{d}_{n}", d, "cluster0", n, ";".join(["0"] * 9), ";".join(["0"] * 3)])
    safe = SafeSubmission(sample, tmp_path / "out" / "submission.csv")
    pools = []

    class CountingPool(workers_mod.WorkerPool):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            # an earlier pool must be gone before the next one is built (both would sit on the same GPUs)
            assert not any(s.proc.is_alive() for p in pools for s in p.slots)
            pools.append(self)

    monkeypatch.setattr(workers_mod, "WorkerPool", CountingPool)
    seen: dict = {}

    def map_fn(fm, workdir, deadline_s):
        validate(fm)
        is_up = Path(workdir).name.startswith("work_up_")
        seen[(fm.dataset, is_up)] = fm
        reg = fm.images if is_up else fm.images[:3]
        return FolderResult("ok", [{m: (np.eye(3), np.array([0.1, 0.2, 0.3])) for m in reg}])

    rc = RunConfig(backend="stub", devices=[None], n_cheap=40, chunk_pairs=4, min_covisibility=0.2, map_slots=1,
                   per_image_s=0.0, map_floor_s=1.0, map_min_s=0.1, grace_s=10.0, map_wait_grace_s=5.0, poll_s=0.05,
                   upgrade={**UP, "n_kp": 60})
    t = time.time()
    dl = Deadline(t, t + 200, t + 230, t + 260, t + 290)
    res = run_pipeline(handles, cfg, dl, safe, tmp_path / "out", rc=rc, map_fn=map_fn)
    rep = res["report"]
    assert res["ok"] and validate_submission(safe.out_path, sample) == [], rep
    u = rep["upgrade"]
    assert u["status"] == "done" and u["reason"] is None, u
    assert len(pools) == 2                                            # phase 1 and ONE upgrade pool for both folders
    assert pools[1].kwargs["n_cheap"] == 60 and pools[1].kwargs["tag"] == "k10"
    assert not any(s.proc.is_alive() for p in pools for s in p.slots)
    for d, h in handles.items():
        f = u["folders"][d]
        assert f["match_status"] == "ok" and f["replaced"], f
        base = matching.load_store(h.folder, "main")
        up = matching.load_store(h.folder, "k10")
        kept = upg.kept_pairs(base, 0.2)
        assert len(kept) > 0 and f["selected_pairs"] == len(kept) == f["matched_pairs"]
        assert np.flatnonzero(up["status"] == matching.OK).tolist() == kept.tolist()      # only the selected pairs ran
        cheap_fm, up_fm = seen[(d, False)], seen[(d, True)]
        assert set(up_fm.pairs) == set(cheap_fm.pairs) and len(up_fm.pairs) == len(kept)
        assert all(len(v) == 40 for v in cheap_fm.keypoints.values())
        assert all(len(v) == 60 for v in up_fm.keypoints.values())
        assert max(int(p.idx.max()) for p in cheap_fm.pairs.values()) < 40
        assert max(int(p.idx.max()) for p in up_fm.pairs.values()) >= 40
        assert safe.registered(d) == len(h.manifest()["images"])


@needs_sample
@pytest.mark.parametrize("cheap_n,up_n,gain,replaced", [(6, 6, 0, True), (6, 6, 1, False), (6, 7, 1, True), (6, 5, 1, False)])
def test_min_registered_gain(tmp_path, cheap_n, up_n, gain, replaced):
    s = setup(tmp_path, cheap_n=cheap_n, up_n=up_n)
    res, _ = go(s, tmp_path, up={"min_registered_gain": gain})
    assert all(f["replaced"] is replaced for f in res["report"]["upgrade"]["folders"].values())
    assert all(s.safe.registered(d) == (up_n if replaced else cheap_n) for d in s.ds)
