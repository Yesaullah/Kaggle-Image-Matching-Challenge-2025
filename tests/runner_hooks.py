"""Stub hooks for `python -m imc.runner` (selected with env IMC_RUNNER_HOOKS=tests.runner_hooks:ok|hang). Tests only."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from imc.colmap_bridge import FolderResult


def _names(folder) -> list[str]:
    return json.loads((Path(folder) / "manifest.json").read_text())["images"]


def _base() -> dict:
    def map_fn(fm, workdir, deadline_s):
        return FolderResult("ok", [{n: (np.eye(3), np.array([0.1, 0.2, 0.3])) for n in _names(fm.folder)}])

    return dict(match_fn=lambda hs, stop, pool_ref: {"wall_s": 0.0},
                assemble_fn=lambda folder, mc: SimpleNamespace(folder=folder), map_fn=map_fn, ready_fn=lambda h: True)


def ok(handles, out) -> dict:
    return _base()


def hang(handles, out) -> dict:
    """Main thread blocks forever in ready_fn and the last-resort exit does nothing: only the parent can end this child."""
    kw = _base()

    def ready(h):
        time.sleep(10000)

    kw.update(match_fn=lambda hs, stop, pool_ref: time.sleep(10000), ready_fn=ready, exit_fn=lambda code: time.sleep(10000))
    return kw
