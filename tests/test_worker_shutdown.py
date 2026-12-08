import sys
import threading
import time

import pytest

from imc import cache
from imc.folders import read_rgb
from imc.workers import Chunk, StubExtractor, WorkerPool
from tests.worker_stubs import make_spec

STUB = "imc.workers:StubExtractor"
HANG = "tests.worker_stubs:HangStub"
KW = {"n_kp": 20, "glob_dim": 8, "desc_shape": (2, 4, 4)}
GRACE = 1.0


@pytest.fixture()
def spec(tmp_path):
    return make_spec(tmp_path / "imgs", "A", 6, seed=3)


def chunks(spec, tmp_path, groups):
    return [Chunk("A", str(tmp_path / "c"), str(spec.image_dir), [(i, spec.images[i]) for i in g]) for g in groups]


def hang_kw(spec, idx):
    return {**KW, "hang_key": StubExtractor.image_key(read_rgb(spec.image_dir / spec.images[idx]))}


def run_with_timer(pool, chs, after=1.5):
    t = threading.Timer(after, pool.shutdown_now, args=(GRACE,))
    t.start()
    t0 = time.time()
    try:
        res, stopped = pool.extract(chs)
    finally:
        t.cancel()
    return res, stopped, time.time() - t0


def test_hung_worker_is_killed_and_extract_returns(tmp_path, spec):
    with WorkerPool(HANG, hang_kw(spec, 2), [None, None]) as pool:
        pool.start()
        res, stopped, dt = run_with_timer(pool, chunks(spec, tmp_path, [[2], [3]]))
        assert stopped and dt < 1.5 + GRACE + 5
        assert all(not s.proc.is_alive() for s in pool.slots)
    assert pool.shutdown_requested


def test_no_respawn_or_requeue_after_shutdown(tmp_path, spec):
    with WorkerPool(HANG, hang_kw(spec, 0), [None]) as pool:
        pool.start()
        pids = [s.proc.pid for s in pool.slots]
        res, stopped, _ = run_with_timer(pool, chunks(spec, tmp_path, [[0, 1], [4]]))
        assert [s.proc.pid for s in pool.slots] == pids and all(s.respawns == 0 for s in pool.slots)
        assert all(not s.proc.is_alive() for s in pool.slots)
        assert (("A", 0) not in res) and (("A", 4) not in res)
        assert sorted(c.items[0][0] for c in pool.unfinished) == [0, 4]   # in-flight chunk plus the undispatched one


def test_completed_chunks_before_shutdown_are_done(tmp_path, spec):
    with WorkerPool(HANG, hang_kw(spec, 5), [None]) as pool:
        pool.start()
        res, stopped, _ = run_with_timer(pool, chunks(spec, tmp_path, [[0, 1], [2], [5], [3]]), after=3.0)
        assert stopped
        assert {k for k in res} == {("A", 0), ("A", 1), ("A", 2)}
        assert all(v[0] == "ok" for v in res.values())
        assert sorted(c.items[0][0] for c in pool.unfinished) == [3, 5]
        assert cache.is_done(str(tmp_path / "c"), 1) and not cache.is_done(str(tmp_path / "c"), 5)


def test_normal_run_unaffected(tmp_path, spec):
    with WorkerPool(STUB, KW, [None, None]) as pool:
        pool.start()
        res, stopped = pool.extract(chunks(spec, tmp_path, [[0, 1], [2, 3], [4, 5]]))
    assert not stopped and len(res) == 6 and pool.unfinished == [] and not pool.shutdown_requested


def test_shutdown_before_extract_returns_immediately(tmp_path, spec):
    with WorkerPool(STUB, KW, [None]) as pool:
        pool.start()
        pool.shutdown_now(0.2)
        t0 = time.time()
        res, stopped = pool.extract(chunks(spec, tmp_path, [[0], [1]]))
    assert stopped and res == {} and len(pool.unfinished) == 2 and time.time() - t0 < 3


@pytest.mark.skipif(sys.platform == "win32", reason="Windows terminate() is TerminateProcess, SIGTERM cannot be ignored there")
def test_sigterm_ignoring_worker_is_killed(tmp_path, spec):
    with WorkerPool("tests.worker_stubs:StubbornHangStub", hang_kw(spec, 2), [None, None]) as pool:
        pool.start()
        res, stopped, dt = run_with_timer(pool, chunks(spec, tmp_path, [[2], [3]]))
        assert stopped and dt < 1.5 + GRACE + 10
        assert all(not s.proc.is_alive() for s in pool.slots)
