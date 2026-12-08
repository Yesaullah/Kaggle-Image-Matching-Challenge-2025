"""Hooks for the M8 Linux smoke (IMC_RUNNER_HOOKS=tests.smoke_hooks:<name>). Smoke/tests only, importable under spawn.

Every descendant process records its PID in a file under env SMOKE_PID_DIR (<role>_<pid>.pid) so the smoke can check that
nothing survives the parent's kill. The processes ignore SIGTERM (POSIX), so only SIGKILL of the whole group ends them.
  hang_tree  : real WorkerPool (hung, SIGTERM-ignoring workers, each with a SIGTERM-ignoring grandchild) + a real
               colmap_bridge.run_in_subprocess mapper child (stub body, same process group, also with a grandchild); the
               main thread blocks in ready_fn and exit_fn does nothing, so only the parent's timeout can end the child.
  self_exit  : same tree, but exit_fn stays the default os._exit: the runner's own watchdog must finish it.
  stub_map_only : only a stub map_fn (D case when pycolmap is missing); matching/assemble stay real.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from imc import colmap_bridge as cb
from imc.workers import Chunk, ExtractJob, StubExtractor, WorkerPool
from tests.runner_hooks import _base, _names

GC_CODE = ("import os, signal, time\n"
           "if os.name != 'nt':\n    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
           "time.sleep(10000)\n")

MAPPER_CODE = (
    "import os, signal, subprocess, sys, time\n"
    "from pathlib import Path\n"
    "if os.name != 'nt':\n    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "d = os.environ.get('SMOKE_PID_DIR')\n"
    "def rec(role, pid):\n"
    "    if d:\n"
    "        Path(d).mkdir(parents=True, exist_ok=True)\n"
    "        (Path(d) / f'{role}_{pid}.pid').write_text(str(pid))\n"
    "rec('mapper', os.getpid())\n"
    f"gc = subprocess.Popen([sys.executable, '-c', {GC_CODE!r}], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
    "stderr=subprocess.DEVNULL)\n"
    "rec('mapper_gc', gc.pid)\n"
    "time.sleep(10000)\n")


def record_pid(role: str, pid: int | None = None) -> None:
    d = os.environ.get("SMOKE_PID_DIR")
    if d:
        pid = pid or os.getpid()
        Path(d).mkdir(parents=True, exist_ok=True)
        (Path(d) / f"{role}_{pid}.pid").write_text(str(pid))


class PidHangExtractor(StubExtractor):
    """Pool worker that records its PID, ignores SIGTERM, starts a SIGTERM-ignoring grandchild, then hangs on every image."""

    def __init__(self, **kw):
        super().__init__(**kw)
        if os.name != "nt":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        record_pid("worker")
        gc = subprocess.Popen([sys.executable, "-c", GC_CODE], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
        record_pid("worker_gc", gc.pid)

    def __call__(self, rgb):
        while True:
            time.sleep(0.2)


def _hang_match(handles, stop, pool_ref) -> dict:
    from tests.worker_stubs import make_images
    base = Path(os.environ["SMOKE_PID_DIR"])
    names = make_images(base / "imgs", 2)
    chunks = [Chunk("x", str(base / "cache"), str(base / "imgs"), [(i, names[i])], key=f"c{i}") for i in range(2)]
    kw = {"n_kp": 10, "glob_dim": 4, "desc_shape": None}
    with WorkerPool("tests.smoke_hooks:PidHangExtractor", kw, [None, None]) as pool:
        pool_ref["pool"] = pool
        pool.start()
        pool.extract(chunks, stop, ExtractJob())
    return {"wall_s": 0.0}


def _patch_mapper_child() -> None:
    """run_in_subprocess spawns the stub mapper body instead of `-m imc.colmap_bridge`; skip npz saving."""
    real = subprocess.Popen

    def popen(cmd, *a, **kw):
        if isinstance(cmd, list) and "imc.colmap_bridge" in cmd and "--rescue" not in cmd:
            return real([sys.executable, "-c", MAPPER_CODE], *a, **kw)
        return real(cmd, *a, **kw)

    cb.subprocess.Popen = popen
    cb.save_npz = lambda fm, p: None


def _blocking_ready():
    calls = [0]

    def ready(h):
        calls[0] += 1
        if calls[0] == 1:
            return True                       # first folder goes to a mapper thread (spawns the mapper child) ...
        time.sleep(10000)                     # ... then the main thread blocks for good

    return ready


def _tree(exit_noop: bool) -> dict:
    _patch_mapper_child()
    kw = _base()
    kw.update(match_fn=_hang_match, ready_fn=_blocking_ready(), assemble_fn=lambda folder, mc: SimpleNamespace(folder=folder),
              map_fn=lambda fm, workdir, dl: cb.run_in_subprocess(fm, {}, workdir, dl, grace_s=20.0))
    if exit_noop:
        kw["exit_fn"] = lambda code: time.sleep(10000)
    return kw


def hang_tree(handles, out) -> dict:
    return _tree(True)


def self_exit(handles, out) -> dict:
    return _tree(False)


def stub_map_only(handles, out) -> dict:
    from tests.runner_hooks import _base as base
    return {"map_fn": base()["map_fn"]}
