import csv
import json
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from imc import colmap_bridge as cb
from imc.colmap_bridge import FolderResult
from imc.guard import Deadline
from imc.runner import RunConfig, run_pipeline
from imc.safe_csv import SafeSubmission
from imc.submission import validate_submission
from tests.bridge_stubs import SLEEP_FOREVER, patch_stub_child

REAL = Path("data/sample_submission.csv")
ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not REAL.exists(), reason="needs data/sample_submission.csv")


def make_sample(tmp_path, n_ds=3, per=8) -> tuple[Path, dict]:
    """Small sample CSV from the first datasets of the real one, plus fake handles."""
    with open(REAL, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    ds = list(dict.fromkeys(r["dataset"] for r in rows))[:n_ds]
    keep = [r for d in ds for r in [r for r in rows if r["dataset"] == d][:per + 4 * ds.index(d)]]
    p = tmp_path / "sample.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(keep)
    handles = {d: SimpleNamespace(dataset=d, folder=d, manifest=lambda d=d: {"images": [r["image"] for r in keep if r["dataset"] == d]})
               for d in ds}
    return p, handles


def deadline(cheap=20.0, map_end=30.0, final=40.0, hard=50.0) -> Deadline:
    t = time.time()
    return Deadline(t, t + cheap, t + map_end, t + final, t + hard)


def stub_map(models_of=None, behaviour=None):
    behaviour = behaviour or {}

    def map_fn(fm, workdir, deadline_s):
        beh = behaviour.get(fm.dataset)
        if beh == "slow":
            time.sleep(deadline_s)
            return FolderResult("killed", message="stub killed")
        names = models_of(fm.dataset)
        return FolderResult("ok", [{n: (np.eye(3), np.array([0.1, 0.2, 0.3])) for n in names}])

    return map_fn


def fast_rc(**kw) -> RunConfig:
    base = dict(map_slots=2, per_image_s=0.0, map_floor_s=0.5, map_min_s=0.1, grace_s=0.5, map_wait_grace_s=2.0, poll_s=0.05)
    base.update(kw)
    return RunConfig(**base)


def common(tmp_path, **kw):
    sample, handles = make_sample(tmp_path)
    safe = SafeSubmission(sample, tmp_path / "out" / "submission.csv")
    names = lambda d: handles[d].manifest()["images"]  # noqa: E731
    args = dict(assemble_fn=lambda folder, mc: SimpleNamespace(dataset=folder), ready_fn=lambda h: True,
                match_fn=lambda hs, stop, pool_ref: {"wall_s": 0.0})
    args.update(kw)
    return sample, handles, safe, names, args


def run(handles, safe, tmp_path, dl, rc=None, **kw):
    return run_pipeline(handles, {}, dl, safe, tmp_path / "out", rc=rc or fast_rc(), **kw)


def test_happy_path_and_report(tmp_path):
    sample, handles, safe, names, args = common(tmp_path)
    res = run(handles, safe, tmp_path, deadline(), map_fn=stub_map(names), **args)
    assert res["ok"] and validate_submission(safe.out_path, sample) == []
    for d in handles:
        assert safe.registered(d) == len(names(d))
    rep = json.loads(Path(res["report_path"]).read_text())
    assert rep["ok"] and set(rep["folders"]) == set(handles) and set(rep["phases"]) >= {"match", "map"}
    for d, f in rep["folders"].items():
        assert f["status"] == "ok" and f["registered"] == len(names(d)) and f["models"] == [len(names(d))] and not f["killed"]
        assert "wall_s" in f
    assert set(rep["deadline"]) == {"cheap_end", "map_end", "final_write_at", "hard_exit_at"}


def test_slow_mapper_keeps_outliers_others_keep_results(tmp_path):
    sample, handles, safe, names, args = common(tmp_path)
    slow = list(handles)[1]
    dl = deadline(cheap=10.0, map_end=15.0, final=20.0, hard=25.0)
    t0 = time.time()
    res = run(handles, safe, tmp_path, dl, map_fn=stub_map(names, {slow: "slow"}), **args)
    assert time.time() - t0 < 5 and time.time() < dl.final_write_at
    assert res["ok"] and validate_submission(safe.out_path, sample) == []
    assert safe.registered(slow) == 0
    for d in handles:
        if d != slow:
            assert safe.registered(d) == len(names(d))
    f = res["report"]["folders"][slow]
    assert f["status"] == "killed" and f["killed"] is True


def test_slow_matcher_stops_at_cheap_end_and_maps(tmp_path):
    sample, handles, safe, names, args = common(tmp_path, ready_fn=lambda h: False)
    seen = {}

    def match_fn(hs, stop, pool_ref):
        seen["t"] = time.time()
        stop.wait(60)
        seen["stopped"] = stop.is_set()
        return {"stopped": True}

    args["match_fn"] = match_fn
    dl = deadline(cheap=1.0, map_end=20.0, final=30.0, hard=40.0)
    res = run(handles, safe, tmp_path, dl, map_fn=stub_map(names), **args)
    assert seen["stopped"] and time.time() - dl.start < 8
    assert res["ok"] and all(safe.registered(d) == len(names(d)) for d in handles)
    assert any(e["event"] == "stop_event_set" for e in res["report"]["events"])


def test_stuck_matcher_is_abandoned_and_pool_shut_down(tmp_path):
    sample, handles, safe, names, args = common(tmp_path, ready_fn=lambda h: False)
    pool = SimpleNamespace(calls=[])
    pool.shutdown_now = lambda grace: pool.calls.append(grace)
    release = threading.Event()

    def match_fn(hs, stop, pool_ref):
        pool_ref["pool"] = pool
        release.wait(60)                           # ignores stop_event entirely
        return {}

    args["match_fn"] = match_fn
    dl = deadline(cheap=0.5, map_end=20.0, final=30.0, hard=40.0)
    try:
        res = run(handles, safe, tmp_path, dl, rc=fast_rc(grace_s=0.3), map_fn=stub_map(names), **args)
    finally:
        release.set()
    assert pool.calls[0] == 0.3 and pool.calls[-1] == 5.0     # runner grace, then final cleanup
    ev = [e["event"] for e in res["report"]["events"]]
    assert "shutdown_now" in ev and "match_abandoned" in ev
    assert res["ok"] and validate_submission(safe.out_path, sample) == []


def test_match_exception_does_not_stop_mapping(tmp_path):
    sample, handles, safe, names, args = common(tmp_path, ready_fn=lambda h: False)

    def boom(hs, stop, pool_ref):
        raise RuntimeError("matcher exploded")

    args["match_fn"] = boom
    res = run(handles, safe, tmp_path, deadline(), map_fn=stub_map(names), **args)
    assert res["ok"] and validate_submission(safe.out_path, sample) == []
    assert "matcher exploded" in res["report"]["match_error"]
    assert all(safe.registered(d) == len(names(d)) for d in handles)


def test_map_and_assemble_exceptions_keep_fallback(tmp_path):
    sample, handles, safe, names, args = common(tmp_path)
    bad_asm, bad_map = list(handles)[0], list(handles)[1]

    def asm(folder, mc):
        if folder == bad_asm:
            raise ValueError("no store")
        return SimpleNamespace(dataset=folder)

    inner = stub_map(names)

    def map_fn(fm, w, dl):
        if fm.dataset == bad_map:
            raise RuntimeError("mapper blew up")
        return inner(fm, w, dl)

    args["assemble_fn"] = asm
    res = run(handles, safe, tmp_path, deadline(), map_fn=map_fn, **args)
    assert res["ok"] and safe.registered(bad_asm) == 0 and safe.registered(bad_map) == 0
    last = list(handles)[2]
    assert safe.registered(last) == len(names(last))
    assert res["report"]["folders"][bad_map]["status"] == "stage_error"


def test_skipped_time_after_map_end(tmp_path):
    sample, handles, safe, names, args = common(tmp_path)
    t = time.time()
    dl = Deadline(t - 10, t - 8, t - 5, t + 20, t + 30)          # map_end already passed
    res = run(handles, safe, tmp_path, dl, map_fn=stub_map(names), **args)
    assert res["ok"] and all(f["status"] == "skipped_time" for f in res["report"]["folders"].values())
    assert all(safe.registered(d) == 0 for d in handles)


def test_watchdog_hard_exit_with_blocked_main(tmp_path):
    sample, _ = make_sample(tmp_path)
    script = tmp_path / "wd_script.py"
    script.write_text(textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(ROOT)!r})
        from pathlib import Path
        from types import SimpleNamespace
        from imc.guard import Deadline
        from imc.runner import RunConfig, run_pipeline
        from imc.safe_csv import SafeSubmission
        sample = Path({str(sample)!r})
        safe = SafeSubmission(sample, Path({str(tmp_path / "wd_out" / "submission.csv")!r}))
        handles = {{d: SimpleNamespace(folder=d, manifest=lambda: {{"images": ["a.png"]}}) for d in safe.datasets()}}
        t = time.time()
        dl = Deadline(t, t + 1.0, t + 1.5, t + 2.5, t + 4.0)
        def map_fn(fm, workdir, deadline_s):
            time.sleep(10_000)
        rc = RunConfig(map_slots=1, map_floor_s=1, map_min_s=0.1, poll_s=0.05, grace_s=0.2, map_wait_grace_s=10_000, exit_grace_s=0.5)
        run_pipeline(handles, {{}}, dl, safe, {str(tmp_path / "wd_out")!r}, rc=rc, map_fn=map_fn,
                     assemble_fn=lambda f, m: SimpleNamespace(dataset=f), ready_fn=lambda h: True,
                     match_fn=lambda hs, stop, pr: {{}})
        print("RETURNED")   # must not be reached: main waits on the mapper forever
    """))
    t0 = time.time()
    p = subprocess.run([sys.executable, str(script)], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    wall = time.time() - t0
    assert p.returncode == 0, p.stderr[-500:]
    assert "RETURNED" not in p.stdout
    assert wall < 4.0 + 15                                             # hard_exit + interpreter start/import slack
    out = tmp_path / "wd_out"
    assert validate_submission(out / "submission.csv", sample) == []
    rep = json.loads((out / "run_report.json").read_text())
    assert rep.get("hard_exit") is True


def child_map(procs):
    def map_fn(fm, workdir, deadline_s):
        return cb.run_in_subprocess(fm, None, workdir, deadline_s, on_spawn=procs.append, grace_s=100)
    return map_fn


def test_watchdog_kills_stuck_child_and_run_returns_without_exit(tmp_path, monkeypatch):
    patch_stub_child(monkeypatch, SLEEP_FOREVER)
    sample, handles, safe, names, args = common(tmp_path)
    procs, exits = [], []
    dl = deadline(cheap=1.0, map_end=1.5, final=2.5, hard=30.0)
    t0 = time.time()
    res = run(handles, safe, tmp_path, dl, rc=fast_rc(map_floor_s=20, map_wait_grace_s=60), map_fn=child_map(procs),
              exit_fn=exits.append, **args)
    assert time.time() - t0 < 15 and not exits
    assert procs and all(p.poll() is not None for p in procs)
    assert res["ok"] and validate_submission(safe.out_path, sample) == []
    hs = [e for e in res["report"]["events"] if e["event"] == "hard_stop"]
    assert hs and hs[0]["by"] == "final_write_at" and hs[0]["killed_children"] >= 1


def test_finally_kills_children_of_abandoned_mapper_threads(tmp_path, monkeypatch):
    patch_stub_child(monkeypatch, SLEEP_FOREVER)
    sample, handles, safe, names, args = common(tmp_path)
    procs = []
    dl = deadline(cheap=1.0, map_end=1.5, final=30.0, hard=40.0)
    res = run(handles, safe, tmp_path, dl, rc=fast_rc(map_floor_s=20, map_wait_grace_s=0.5), map_fn=child_map(procs), **args)
    assert procs and all(p.poll() is not None for p in procs)
    assert any(e["event"] == "map_abandoned" for e in res["report"]["events"])
    assert res["ok"] and validate_submission(safe.out_path, sample) == []


def test_map_cap_formula():
    assert RunConfig().map_cap(10) == 120.0 and RunConfig().map_cap(100) == 600.0       # defaults unchanged
    rc = RunConfig(per_image_s=0.1, map_exponent=2.0, map_floor_s=5)
    assert rc.map_cap(10) == 10.0 and rc.map_cap(100) == 1000.0 and rc.map_cap(1) == 5.0
    assert RunConfig.from_cfg({"guard": {"map_exponent": 1.5}}).map_exponent == 1.5
