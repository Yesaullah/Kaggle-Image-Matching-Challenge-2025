import time
from types import SimpleNamespace

from imc import colmap_bridge as cb
from tests.bridge_stubs import LEAVE_MODEL_THEN_SLEEP, SLEEP_FOREVER, patch_stub_child

FM = SimpleNamespace()


def test_parent_kill_rescues_models_from_disk(tmp_path, monkeypatch):
    patch_stub_child(monkeypatch, LEAVE_MODEL_THEN_SLEEP)      # child ignores cancellation, leaves a model on disk
    t0 = time.time()
    res = cb.run_in_subprocess(FM, None, tmp_path, deadline_s=0.5, grace_s=1.5)
    assert 1.5 < time.time() - t0 < 15                           # parent waited deadline + grace
    assert res.status == "partial" and len(res.models) == 1 and len(res.models[0]) == 3
    assert not cb.live_children()


def test_parent_kill_without_models_is_killed(tmp_path, monkeypatch):
    patch_stub_child(monkeypatch, SLEEP_FOREVER)
    res = cb.run_in_subprocess(FM, None, tmp_path, deadline_s=0.3, grace_s=0.5)
    assert res.status == "killed" and res.models == []
    assert not cb.live_children()


def test_external_kill_and_on_spawn(tmp_path, monkeypatch):
    patch_stub_child(monkeypatch, SLEEP_FOREVER)
    procs = []
    import threading
    threading.Timer(1.0, cb.kill_children).start()
    res = cb.run_in_subprocess(FM, None, tmp_path, deadline_s=60, on_spawn=procs.append, grace_s=60)
    assert len(procs) == 1 and procs[0].poll() is not None
    assert res.status == "mapper_error"
