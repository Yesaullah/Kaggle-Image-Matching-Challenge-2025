"""M8 helpers for the final notebook: competition-root lookup, dataset-to-folder resolution, offline installs.

No torch import here (the notebook parent process must never initialise CUDA).
"""
from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from .log import get_logger

log = get_logger(__name__)

FLEXGLUE_SHA256 = "d7371f743b8cdc4adf723c2aa05b181587fe4bc177fced139697975dff790068"
_TRUTHY = {"1", "true", "yes", "on", "y", "t"}


def _walk_find(root: Path, name: str, max_depth: int):
    """Yield files called `name` below `root` up to `max_depth` directory levels (bounded: /kaggle/input can hold tens of thousands of files)."""
    root = Path(root)
    base = len(root.parts)
    for dp, dns, fns in os.walk(root):
        if len(Path(dp).parts) - base >= max_depth:
            dns[:] = []
        if name in fns:
            yield Path(dp) / name


def find_competition_root(input_dir, max_depth: int = 6) -> Path:
    """The directory holding a sample_submission.csv that has a sibling test/ dir; the shortest path wins. Raises FileNotFoundError."""
    cands = [p.parent for p in _walk_find(Path(input_dir), "sample_submission.csv", max_depth) if (p.parent / "test").is_dir()]
    if not cands:
        raise FileNotFoundError(f"no sample_submission.csv with a sibling test/ under {input_dir}")
    cands.sort(key=lambda p: (len(p.parts), str(p)))
    return cands[0]


def is_rerun() -> bool:
    """KAGGLE_IS_COMPETITION_RERUN: any non-empty value except 0/false/no counts; M8_RERUN: truthy values only (local emulation)."""
    v = os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
    if v and v not in ("0", "false", "no"):
        return True
    return os.environ.get("M8_RERUN", "").strip().lower() in _TRUTHY


def resolve_specs(sample_csv, comp_root, allow_train: bool = False) -> tuple[dict, dict]:
    """({dataset: {"image_dir", "images"}}, {dataset: "test"|"train"|"missing"}) for every dataset of the sample, sorted.

    test/<ds> wins; train/<ds> only if allow_train. A dataset without a folder is left out of the specs (its rows stay fallback rows).
    """
    comp_root = Path(comp_root)
    names: dict[str, set] = {}
    with open(sample_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            names.setdefault(r["dataset"], set()).add(str(r["image"]))
    specs: dict[str, dict] = {}
    sources: dict[str, str] = {}
    for ds in sorted(names):
        t, tr = comp_root / "test" / ds, comp_root / "train" / ds
        if t.is_dir():
            src, d = "test", t
        elif allow_train and tr.is_dir():
            src, d = "train", tr
        else:
            sources[ds] = "missing"
            continue
        sources[ds] = src
        specs[ds] = {"image_dir": str(d), "images": sorted(names[ds])}
    return specs, sources


def find_builder(input_dir) -> Path:
    """The builder kernel's root: parent of the directory that holds flexglue.pth. Raises FileNotFoundError."""
    found = sorted(_walk_find(Path(input_dir), "flexglue.pth", 8), key=lambda p: (len(p.parts), str(p)))
    if not found:
        raise FileNotFoundError(f"no flexglue.pth under {input_dir}")
    return found[0].parent.parent


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


# module -> (wheel glob prefix in builder/wheels or None, pip requirement name)
_WHEELS = {"flexglue": ("flexglue-", "flexglue"), "lightglue": ("lightglue-", "lightglue"), "dad": ("dad_detector-", "dad-detector"),
           "kornia": (None, "kornia"), "kornia_rs": (None, "kornia-rs"), "einops": (None, "einops"), "pycolmap": (None, "pycolmap")}
DEFAULT_MODS = tuple(_WHEELS)


PIP_TIMEOUT_S = 900


def _pip(wheels, reqs: list) -> dict:
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", str(wheels), *reqs],
                           capture_output=True, text=True, timeout=PIP_TIMEOUT_S)
        return {"ok": r.returncode == 0, "returncode": r.returncode, "tail": (r.stdout + r.stderr)[-800:]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": None, "tail": f"timeout after {PIP_TIMEOUT_S}s"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "returncode": None, "tail": f"{type(e).__name__}: {e}"}


def install_offline(builder, mods=DEFAULT_MODS) -> dict:
    """Offline pip install of the modules that are not importable. pycolmap goes in its own pip call; if the combined call
    for the others fails, each is retried alone. Per-module results are recorded; never raises."""
    out: dict = {"requested": [], "errors": [], "missing_after": [], "per_module": {}, "calls": []}
    try:
        wheels = Path(builder) / "wheels"
        need: dict = {}
        for mod in mods:
            if importlib.util.find_spec(mod) is not None:
                continue
            prefix, dist = _WHEELS.get(mod, (None, mod))
            found = sorted(wheels.glob(prefix + "*.whl")) if prefix else []
            need[mod] = str(found[0]) if found else dist
        out["requested"] = list(need.values())
        main_mods = [m for m in need if m != "pycolmap"]
        groups = ([main_mods] if main_mods else []) + ([["pycolmap"]] if "pycolmap" in need else [])
        for grp in groups:
            res = _pip(wheels, [need[m] for m in grp])
            out["calls"].append({"mods": grp, **res})
            if res["ok"]:
                for m in grp:
                    out["per_module"][m] = "ok"
            elif len(grp) > 1:
                for m in grp:
                    r1 = _pip(wheels, [need[m]])
                    out["per_module"][m] = "ok" if r1["ok"] else r1["tail"][-300:]
                    if not r1["ok"]:
                        out["errors"].append(f"{m}: {r1['tail'][-200:]}")
            else:
                out["per_module"][grp[0]] = "ok" if res["ok"] else res["tail"][-300:]
                if not res["ok"]:
                    out["errors"].append(f"{grp[0]}: {res['tail'][-200:]}")
        importlib.invalidate_caches()
        out["missing_after"] = [m for m in mods if importlib.util.find_spec(m) is None]
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"{type(e).__name__}: {e}")
    return out


def prepare_stop_time(cfg: dict, start: float) -> float:
    """Epoch time at which the prepare child stops extraction: start + prepare_frac * (cheap_end - start)."""
    from .guard import Deadline
    g = cfg.get("guard") or {}
    dl = Deadline.from_cfg(g, start=start)
    return dl.start + float(g.get("prepare_frac", 0.35)) * (dl.cheap_end - dl.start)
