"""Stub mapper children for colmap_bridge.run_in_subprocess tests (no pycolmap needed)."""
import subprocess
import sys
from pathlib import Path

from imc import colmap_bridge as cb

SLEEP_FOREVER = "import time; time.sleep(10000)"
LEAVE_MODEL_THEN_SLEEP = (
    "import sys, time, pathlib\n"
    "w = pathlib.Path(sys.argv[sys.argv.index('--work') + 1]) / 'sparse' / '0'\n"
    "w.mkdir(parents=True); (w / 'images.bin').write_bytes(b'x')\n"
    "time.sleep(10000)\n")

RESCUE_STUB = """
import sys, json, pathlib
sp, out = pathlib.Path(sys.argv[1]), sys.argv[2]
models = []
if (sp / '0' / 'images.bin').exists():
    R = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    models = [{n: [R, [0, 0, 0]] for n in ('a.png', 'b.png', 'c.png')}]
pathlib.Path(out).write_text(json.dumps({'status': 'ok', 'models': models}))
"""


def patch_stub_child(monkeypatch, code: str) -> None:
    """Make run_in_subprocess spawn `python -c code <original child args>` and skip npz saving / real model reading."""
    real = subprocess.Popen

    def popen(cmd, *a, **kw):
        if "-c" in cmd[:2] or "--rescue" in cmd:                 # not the mapper child: leave untouched
            return real(cmd, *a, **kw)
        return real([sys.executable, "-c", code, *cmd[3:]], *a, **kw)

    def rescue_cmd(sparse, out):                                 # stands in for the real rescue child
        return [sys.executable, "-c", RESCUE_STUB, str(sparse), str(out)]

    monkeypatch.setattr(cb.subprocess, "Popen", popen)
    monkeypatch.setattr(cb, "save_npz", lambda fm, p: None)
    monkeypatch.setattr(cb, "_rescue_cmd", rescue_cmd)
