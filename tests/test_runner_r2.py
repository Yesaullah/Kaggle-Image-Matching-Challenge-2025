"""Review round 2: isolation, concurrent consolidate, closed flag, watchdog resilience, optional behaviours."""
import csv as csvmod
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from imc import matching
from imc.assign import rows_for_dataset
from imc.colmap_bridge import FolderResult
from imc.config import load_config
from imc.isolate import child_cmd, ensure_valid_csv, run_isolated
from imc.pipeline import prepare_all
from imc.runner import RunConfig
from imc.safe_csv import SafeSubmission
from imc.submission import validate_submission
from tests.test_runner import REAL, common, deadline, fast_rc, make_sample, run, stub_map
from tests.worker_stubs import make_spec

needs_sample = pytest.mark.skipif(not REAL.exists(), reason="needs data/sample_submission.csv")
EX = "imc.workers:StubExtractor"
KW = {"n_kp": 60, "glob_dim": 16, "desc_shape": (4, 8, 8)}


# ---------------------------------------------------------------- run_isolated
@needs_sample
def test_isolated_hung_child_is_killed_csv_valid(tmp_path):
    sample, _ = make_sample(tmp_path)
    csv = tmp_path / "out" / "submission.csv"
    t0 = time.time()
    info = run_isolated([sys.executable, "-c", "import time; time.sleep(1000)"], 2.0, csv, sample)
    assert info["status"] == "timeout" and time.time() - t0 < 30
    assert info["csv"] == "valid" and validate_submission(csv, sample) == []


@needs_sample
def test_isolated_corrupt_csv_restores_bak(tmp_path):
    sample, handles = make_sample(tmp_path)
    csv = tmp_path / "out" / "submission.csv"
    safe = SafeSubmission(sample, csv)
    d = list(handles)[0]
    names = handles[d].manifest()["images"]
    rows = list(csvmod.DictReader(open(sample, newline="", encoding="utf-8")))
    asg = {n: ("cluster0", (np.eye(3), np.zeros(3))) for n in names}
    assert safe.replace_folder(d, rows_for_dataset([r for r in rows if r["dataset"] == d], asg))
    assert safe.registered(d) == len(names) and csv.with_name("submission.csv.bak").exists()
    code = f"open(r'{csv}', 'w').write('garbage')"
    info = run_isolated([sys.executable, "-c", code], 30, csv, sample)
    assert info["status"] == "ok" and info["csv"] == "restored_bak"
    assert validate_submission(csv, sample) == []


@needs_sample
def test_isolated_no_bak_falls_back(tmp_path):
    sample, _ = make_sample(tmp_path)
    csv = tmp_path / "out" / "submission.csv"
    csv.parent.mkdir()
    csv.write_text("junk")
    assert ensure_valid_csv(csv, sample) == "fallback" and validate_submission(csv, sample) == []


def test_child_cmd_shape():
    c = child_cmd("c.yaml", "out", 123.5, "h.json", "s.csv", "rc.json")
    assert c[1:3] == ["-m", "imc.runner"] and "--rc-json" in c and c[c.index("--start") + 1] == "123.5"


# ---------------------------------------------------------------- concurrent consolidate
def test_concurrent_consolidate_real(tmp_path):
    cfg = load_config("configs/default.yaml")
    cfg["pipeline"]["workers"].update(chunk_images=3, chunk_pairs=4)
    cfg["pipeline"]["pairs"].update(match_budget_s=100, pairs_per_s=1, derate=0.5, k_min=3)
    cfg["pipeline"]["n_cheap"] = 40
    handles = prepare_all({"A": make_spec(tmp_path / "imgs", "A", 9, seed=1)}, cfg, EX, KW, devices=[None], cache_root=tmp_path / "cache")
    folder = handles["A"].folder
    chunks, _ = matching.plan_chunks(handles, "main", 4)
    for c in chunks:                                            # fake shards: every pair OK with 2 matches
        recs = [{"pair": p, "status": matching.OK, "idx": np.array([[0, 0], [1, 1]]), "score": np.ones(2), "covis": 0.9,
                 "stop_layer": 0, "sec": 0.1} for p, _, _ in c.items]
        matching.write_shard(folder, "main", c.key, recs)
    errs = []

    def go():
        try:
            for _ in range(15):
                matching.consolidate(folder, "main", n_cheap=40)
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))

    ts = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errs == []
    s = matching.load_store(folder, "main")
    assert (s["status"] == matching.OK).all()
    assert not list(Path(folder).glob(".*.tmp"))


# ---------------------------------------------------------------- closed flag
@needs_sample
def test_abandoned_mapper_thread_never_spawns_child_after_close(tmp_path):
    sample, handles, safe, names, args = common(tmp_path)
    release = threading.Event()
    spawned = []

    def slow_assemble(folder, mc):
        release.wait(30)
        return SimpleNamespace(dataset=folder)

    def map_fn(fm, workdir, dl):
        spawned.append(fm.dataset)
        return FolderResult("ok", [{n: (np.eye(3), np.zeros(3)) for n in names(fm.dataset)}])

    args["assemble_fn"] = slow_assemble
    dl = deadline(cheap=0.5, map_end=1.0, final=2.0, hard=3.0)
    rc = fast_rc(map_wait_grace_s=0.5, join_s=0.3, map_floor_s=0.5)
    res = run(handles, safe, tmp_path, dl, rc=rc, map_fn=map_fn, **args)
    assert res["ok"]
    release.set()
    time.sleep(0.5)
    assert spawned == []
    assert all(safe.registered(d) == 0 for d in handles)
    assert validate_submission(safe.out_path, sample) == []
    assert json.loads(Path(res["report_path"]).read_text())["ok"]


# ---------------------------------------------------------------- watchdog survives exceptions
@needs_sample
def test_watchdog_iteration_exception_does_not_kill_watchdog(tmp_path):
    sample, handles, safe, names, args = common(tmp_path)

    class Flaky:
        """Deadline proxy whose expired() raises for the first calls on final_write_at."""

        def __init__(self, dl):
            self.dl, self.n = dl, 0

        def __getattr__(self, k):
            return getattr(self.dl, k)

        def expired(self, phase):
            if phase == "final_write_at" and self.n < 3:
                self.n += 1
                raise RuntimeError("boom")
            return self.dl.expired(phase)

    dl = Flaky(deadline(cheap=0.3, map_end=0.6, final=1.0, hard=1.3))
    run(handles, safe, tmp_path, dl, rc=fast_rc(exit_grace_s=0.3, grace_s=0.2), map_fn=stub_map(names), exit_fn=lambda c: None, **args)
    assert dl.n >= 3
    assert validate_submission(safe.out_path, sample) == []


# ---------------------------------------------------------------- config and options (all default OFF)
def test_defaults_unchanged_and_grace_ordering():
    rc = RunConfig()
    assert rc.match_order == "priority" and rc.map_cap_mode == "plain" and rc.map_threads_auto is False
    assert rc.child_grace() < rc.map_wait_grace_s
    assert RunConfig(child_grace_s=100, map_wait_grace_s=30).child_grace() < 30
    assert rc.colmap_cfg() == rc.colmap


def test_fair_cap_formula():
    rc = RunConfig(map_slots=2, map_exponent=1.0, map_floor_s=10)
    assert rc.fair_cap(100, [100, 100, 200], 400) == pytest.approx(200.0)
    assert rc.fair_cap(200, [100, 100, 200], 400) == pytest.approx(400.0)
    assert rc.fair_cap(1, [1, 1000], 400) == 10                 # floor
    assert rc.fair_cap(5, [5], -3) == 10                        # no time left: floor


def test_threads_auto_sets_num_threads():
    rc = RunConfig(map_slots=2, map_threads_auto=True)
    assert rc.colmap_cfg()["num_threads"] == max(1, (os.cpu_count() or 1) // 2)


@needs_sample
def test_fair_mode_end_to_end(tmp_path):
    sample, handles, safe, names, args = common(tmp_path)
    rc = fast_rc(map_cap_mode="fair", map_floor_s=0.5, map_slots=1)
    res = run(handles, safe, tmp_path, deadline(), rc=rc, map_fn=stub_map(names), **args)
    assert res["ok"] and all(f["status"] == "ok" for f in res["report"]["folders"].values())
    assert all(f["deadline_s"] >= 0.5 for f in res["report"]["folders"].values())


def test_plan_chunks_folder_order(tmp_path):
    cfg = load_config("configs/default.yaml")
    cfg["pipeline"]["workers"].update(chunk_images=3, chunk_pairs=4)
    cfg["pipeline"]["pairs"].update(match_budget_s=100, pairs_per_s=1, derate=0.5, k_min=3)
    cfg["pipeline"]["n_cheap"] = 40
    specs = {"A": make_spec(tmp_path / "imgs", "A", 9, seed=1), "B": make_spec(tmp_path / "imgs", "B", 5, seed=2)}
    handles = prepare_all(specs, cfg, EX, KW, devices=[None, None], cache_root=tmp_path / "cache")
    ch, total = matching.plan_chunks(handles, "main", 4, order="folder")
    ds = [c.dataset for c in ch]
    assert ds == sorted(ds, key=lambda d: 0 if d == "B" else 1)        # all of the smaller folder B first
    pri, total2 = matching.plan_chunks(handles, "main", 4)
    assert total == total2 and len(ch) == len(pri)
    with pytest.raises(ValueError):
        matching.plan_chunks(handles, "main", 4, order="nope")


# ---------------------------------------------------------------- real child process: python -m imc.runner via run_isolated
def _child_setup(tmp_path, hooks):
    """Child entry with stub hooks (env IMC_RUNNER_HOOKS). M8 note: call run_isolated with log_path and
    timeout_s = isolate.child_timeout(start, cfg) (= start + hard_exit_s + exit_grace_s + 60 - now)."""
    sample, handles = make_sample(tmp_path)
    spec = {}
    for d, h in handles.items():
        f = tmp_path / "cache" / d
        f.mkdir(parents=True)
        (f / "manifest.json").write_text(json.dumps({"images": h.manifest()["images"]}))
        spec[d] = str(f)
    (tmp_path / "handles.json").write_text(json.dumps(spec))
    (tmp_path / "rc.json").write_text(json.dumps({"grace_s": 0.5, "exit_grace_s": 1.0, "map_floor_s": 5, "map_min_s": 0.1,
                                                  "per_image_s": 0.0, "poll_s": 0.05, "map_wait_grace_s": 3}))
    env = {"IMC_RUNNER_HOOKS": hooks, "IMC_GUARD_CHEAP_END_S": "4", "IMC_GUARD_MAP_END_S": "6",
           "IMC_GUARD_FINAL_WRITE_S": "8", "IMC_GUARD_HARD_EXIT_S": "9"}
    return sample, handles, env


@needs_sample
def test_child_process_end_to_end_ok(tmp_path, monkeypatch):
    sample, handles, env = _child_setup(tmp_path, "tests.runner_hooks:ok")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    out = tmp_path / "out"
    cmd = child_cmd("configs/default.yaml", out, time.time(), tmp_path / "handles.json", sample, tmp_path / "rc.json")
    info = run_isolated(cmd, 120, out / "submission.csv", sample, log_path=tmp_path / "child.log")
    log = (tmp_path / "child.log").read_text(errors="replace")
    assert info["status"] == "ok" and info["returncode"] == 0, log[-2000:]
    assert info["csv"] == "valid" and validate_submission(out / "submission.csv", sample) == []
    rep = json.loads((out / "run_report.json").read_text())
    assert rep["ok"] and all(f["status"] == "ok" for f in rep["folders"].values())
    s = SafeSubmission._read(out / "submission.csv")
    assert any(r["scene"] != "outliers" for r in s)


@needs_sample
def test_child_process_hung_is_killed_csv_valid(tmp_path, monkeypatch):
    sample, handles, env = _child_setup(tmp_path, "tests.runner_hooks:hang")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    out = tmp_path / "out"
    cmd = child_cmd("configs/default.yaml", out, time.time(), tmp_path / "handles.json", sample, tmp_path / "rc.json")
    t0 = time.time()
    info = run_isolated(cmd, 15, out / "submission.csv", sample, log_path=tmp_path / "child.log")
    assert info["status"] == "timeout" and time.time() - t0 < 60
    assert info["csv"] == "valid" and validate_submission(out / "submission.csv", sample) == []


def test_child_timeout_helper():
    from imc.isolate import child_timeout
    cfg = {"guard": {"cheap_end_s": 1, "map_end_s": 2, "final_write_s": 3, "hard_exit_s": 100}}
    t = child_timeout(1000.0, cfg, now=1010.0)
    assert t == pytest.approx(100 + RunConfig().exit_grace_s + 60 - 10)
