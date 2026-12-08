"""COLMAP bridge: FolderMatches -> database -> geometric verification -> multi-model incremental mapping.

`run_folder` works in-process; `run_in_subprocess` runs it in a spawned child (killable by deadline, M7).
Child entry point: python -m imc.colmap_bridge --npz IN.npz --out result.json --work DIR --config cfg.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from imc.log import get_logger
from imc.matchset import FolderMatches, load_npz, save_npz, validate

ROOT = Path(__file__).resolve().parent.parent
log = get_logger("colmap_bridge")

# statuses: ok | partial | no_pairs | no_models | mapper_error | killed | invalid
DEFAULTS = {
    "camera_model": "SIMPLE_RADIAL", "num_threads": 4, "random_seed": 0,
    "verify": {"min_num_inliers": 15, "max_error": 4.0, "min_inlier_ratio": 0.0},
    "mapper": {"multiple_models": True, "max_num_models": 50, "max_model_overlap": 20, "min_model_size": 3,
               "min_num_matches": 15, "extract_colors": False, "structure_less_registration_fallback": False},
    "min_match_score": None, "deadline_margin_s": 5.0,
    "split": {"enabled": False},   # imc.scene_split: split a model by its 3D tracks (poses unchanged)
    # small-folder keypoint cap (m16 kres, folder-gated): per-image K by native long side; applied only when the
    # folder's mean K < max_mean_k (train: ETs 1521, vineyard 1600, every other folder >= 3814)
    "small_topk": {"enabled": False, "base_k": 4096, "min_long": 1000, "floor_k": 1024, "max_mean_k": 3000},
}


def k_for_long_side(L: int, base_k: int = 4096, min_long: int = 1000, floor_k: int = 1024) -> int:
    """EXP-001 rule (same as build_m11_arms): base_k for long side >= min_long, else base_k*(L/1024)^2 in [floor_k, base_k]."""
    return base_k if L >= min_long else int(min(base_k, max(floor_k, round(base_k * (L / 1024) ** 2))))


def small_folder_topk(fm: FolderMatches, scfg: dict) -> tuple[FolderMatches, dict]:
    """Keep only matches whose two keypoint indices are inside each image's top-K (DaD stores keypoints best first),
    when the folder is mostly small images. Keypoints are untouched; pairs left without matches are dropped."""
    from PIL import Image

    c = {**DEFAULTS["small_topk"], **(scfg or {})}
    kmax = {}
    for n in fm.images:
        with Image.open(Path(fm.image_dir) / n) as im:
            kmax[n] = k_for_long_side(max(im.size), int(c["base_k"]), int(c["min_long"]), int(c["floor_k"]))
    k_mean = float(np.mean(list(kmax.values()))) if kmax else float(c["base_k"])
    info = {"k_mean": round(k_mean, 1), "k_min": int(min(kmax.values(), default=c["base_k"])), "applied": False}
    if k_mean >= float(c["max_mean_k"]):
        return fm, info
    total = kept = 0
    pairs = {}
    for (a, b), pm in fm.pairs.items():
        idx = np.asarray(pm.idx)
        keep = (idx[:, 0] < kmax[a]) & (idx[:, 1] < kmax[b]) if len(idx) else np.zeros(0, bool)
        total += len(idx)
        kept += int(keep.sum())
        if keep.any():
            pairs[(a, b)] = type(pm)(np.ascontiguousarray(idx[keep]), None if pm.score is None else np.asarray(pm.score)[keep],
                                     pm.pair_score)
    info.update(applied=True, kept_share=round(kept / max(total, 1), 4), pairs_before=len(fm.pairs), pairs_after=len(pairs))
    return type(fm)(fm.dataset, fm.image_dir, fm.images, fm.keypoints, pairs, fm.image_sizes), info


def default_cfg(override: dict | None = None) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


@dataclass
class FolderResult:
    status: str
    models: list[dict] = field(default_factory=list)   # [{name: (R 3x3, t 3)}], descending size
    message: str = ""
    stats: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"status": self.status, "message": self.message, "stats": self.stats,
                "models": [{n: [np.asarray(R).reshape(-1).tolist(), np.asarray(t).tolist()] for n, (R, t) in m.items()}
                           for m in self.models]}

    @staticmethod
    def from_json(d: dict) -> "FolderResult":
        models = [{n: (np.array(r).reshape(3, 3), np.array(t)) for n, (r, t) in m.items()} for m in d["models"]]
        return FolderResult(d["status"], models, d.get("message", ""), d.get("stats", {}))


CAMERA_MODES = ("PER_IMAGE", "PER_SIZE")


def camera_groups(fm: FolderMatches, camera_mode: str) -> list:
    """[(pycolmap CameraMode, image names)] for import_images. PER_IMAGE (default): one camera per image.
    PER_SIZE: one shared camera per image size (width, height), in first-seen order (COLMAP refuses one camera
    across different sizes)."""
    import pycolmap as pc

    if camera_mode not in CAMERA_MODES:
        raise ValueError(f"camera_mode {camera_mode!r} not in {CAMERA_MODES}")
    names = list(fm.images)
    if camera_mode == "PER_IMAGE":
        return [(pc.CameraMode.PER_IMAGE, names)]
    from PIL import Image

    groups: dict = {}
    for n in names:
        with Image.open(Path(fm.image_dir) / n) as im:
            groups.setdefault(im.size, []).append(n)
    return [(pc.CameraMode.SINGLE, g) for g in groups.values()]


def build_database(fm: FolderMatches, db_path: Path, cfg: dict) -> dict:
    """Create a fresh database from the contract. Returns {'n_pairs': .., 'n_matches': ..}."""
    import pycolmap as pc

    db_path = Path(db_path)
    for ext in ("", "-wal", "-shm"):
        p = Path(str(db_path) + ext)
        if p.exists():
            p.unlink()
    pc.Database.open(str(db_path)).close()                    # import_images needs the file to exist
    opts = pc.ImageReaderOptions()
    opts.camera_model = cfg["camera_model"]
    for mode, names in camera_groups(fm, cfg.get("camera_mode", "PER_IMAGE")):
        pc.import_images(str(db_path), str(fm.image_dir), mode, names, opts)
    thr = cfg.get("min_match_score")
    n_pairs = n_matches = 0
    with pc.Database.open(str(db_path)) as db:
        ids = {im.name: im.image_id for im in db.read_all_images()}
        missing = set(fm.images) - set(ids)
        if missing:
            raise RuntimeError(f"images not imported: {sorted(missing)[:3]}")
        with pc.DatabaseTransaction(db):
            for n in fm.images:
                db.write_keypoints(ids[n], np.ascontiguousarray(fm.keypoints[n], np.float32))
            for (a, b), pm in fm.pairs.items():
                idx = np.asarray(pm.idx, np.uint32)
                if thr is not None and pm.score is not None:
                    idx = idx[np.asarray(pm.score) >= thr]
                if len(idx) == 0:
                    continue
                # COLMAP canonicalises the pair order inside write_matches (swapping columns if needed).
                db.write_matches(ids[a], ids[b], np.ascontiguousarray(idx))
                n_pairs += 1
                n_matches += len(idx)
    return {"n_pairs": n_pairs, "n_matches": n_matches}


def verify(db_path: Path, cfg: dict, token=None) -> int:
    """Geometric verification of every pair with matches. Returns the number of verified pairs."""
    import pycolmap as pc

    tv = pc.TwoViewGeometryOptions()
    v = cfg["verify"]
    tv.min_num_inliers = int(v["min_num_inliers"])
    tv.min_inlier_ratio = float(v["min_inlier_ratio"])
    tv.ransac.max_error = float(v["max_error"])
    tv.ransac.random_seed = int(cfg["random_seed"])
    vo = pc.GeometricVerifierOptions()
    vo.num_threads = int(cfg["num_threads"])
    pc.geometric_verification(str(db_path), vo, pc.ExistingMatchedPairingOptions(), tv, token)
    with pc.Database.open(str(db_path)) as db:
        return int(db.num_verified_image_pairs())


def map_models(db_path: Path, image_dir: Path, out_dir: Path, cfg: dict, max_runtime_s: float | None = None,
               token=None, info: list | None = None) -> list[dict]:
    """`info` (optional list) receives one scene-split record per model when cfg["split"]["enabled"]."""
    import pycolmap as pc

    out_dir.mkdir(parents=True, exist_ok=True)
    o = pc.IncrementalPipelineOptions()
    for k, val in cfg["mapper"].items():
        setattr(o, k, val)
    for k, val in (cfg.get("mapper_inner") or {}).items():   # IncrementalMapper options (o.mapper.*), e.g. abs_pose_min_num_inliers
        setattr(o.mapper, k, val)
    o.num_threads = int(cfg["num_threads"])
    o.random_seed = int(cfg["random_seed"])
    if max_runtime_s is not None:
        o.max_runtime_seconds = max(1, int(max_runtime_s))
    recs = pc.incremental_mapping(str(db_path), str(image_dir), str(out_dir), o, cancellation_token=token)
    return _models_from(recs, cfg.get("split"), info)


def read_models_from_dir(out_dir: Path) -> list[dict]:
    """Models COLMAP wrote under `out_dir/<n>/`. When mapping is cancelled pycolmap raises and discards its return
    value, but the interrupted reconstruction is still written to disk ("Keeping reconstruction due to interrupt")."""
    import pycolmap as pc

    recs = {}
    for d in sorted(Path(out_dir).glob("[0-9]*")):
        if d.is_dir() and (d / "images.bin").exists():
            try:
                recs[int(d.name)] = pc.Reconstruction(str(d))
            except Exception:  # noqa: BLE001  (a half-written directory is skipped, never fatal)
                continue
    return _models_from(recs)


def _models_from(recs, split_cfg: dict | None = None, info: list | None = None) -> list[dict]:
    split_on = bool(split_cfg and split_cfg.get("enabled"))
    models = []
    for _, rec in sorted(recs.items()):
        mod = {}
        for iid in rec.reg_image_ids():
            im = rec.images[iid]
            if not im.has_pose:
                continue
            c = im.cam_from_world()
            mod[im.name] = (np.array(c.rotation.matrix(), float), np.array(c.translation, float))
        if mod and split_on:
            from .scene_split import split_model
            kids, rec_info = split_model(rec, mod, split_cfg)
            if info is not None:
                info.append(rec_info)
            models.extend(kids)
        elif mod:
            models.append(mod)
    models.sort(key=lambda d: -len(d))
    return models


def run_folder(fm: FolderMatches, cfg: dict | None, workdir: str | Path, deadline_s: float | None = None) -> FolderResult:
    """In-process pipeline. `deadline_s` = seconds from now (soft: cancels verification, caps mapper runtime)."""
    import pycolmap as pc

    cfg = default_cfg(cfg)
    t0 = time.time()
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    try:
        validate(fm)
    except ValueError as e:
        return FolderResult("invalid", message=str(e))
    if (cfg.get("small_topk") or {}).get("enabled"):
        try:
            fm, stats["small_topk"] = small_folder_topk(fm, cfg["small_topk"])
        except Exception as e:  # noqa: BLE001  (optional: any failure keeps all matches)
            stats["small_topk"] = {"error": f"{type(e).__name__}: {e}"}
    if len(fm.images) < 2 or not any(len(p.idx) for p in fm.pairs.values()):
        return FolderResult("no_pairs", message="fewer than 2 images or no matches")
    soft = None if deadline_s is None else deadline_s - cfg["deadline_margin_s"]
    if soft is not None and soft <= 0:
        return FolderResult("killed", message="deadline too short")
    token = pc.CancellationToken()
    timer = None
    if soft is not None:
        timer = threading.Timer(soft, token.cancel)
        timer.daemon = True
        timer.start()
    try:
        db_path = work / "colmap.db"
        stats.update(build_database(fm, db_path, cfg))
        stats["t_db"] = round(time.time() - t0, 2)
        t1 = time.time()
        stats["n_verified"] = verify(db_path, cfg, token)
        stats["t_verify"] = round(time.time() - t1, 2)
        if stats["n_verified"] == 0:
            return FolderResult("no_pairs", message="no pair survived verification", stats=stats)
        t2 = time.time()
        remaining = None if soft is None else soft - (time.time() - t0)
        split_info: list = []
        extra = {"info": split_info} if (cfg.get("split") or {}).get("enabled") else {}
        models = map_models(db_path, fm.image_dir, work / "sparse", cfg, remaining, token, **extra)
        stats["t_map"] = round(time.time() - t2, 2)
        if split_info:
            stats["split"] = split_info
        stats["n_models"] = len(models)
        if not models:
            return FolderResult("no_models", message="mapper returned no model", stats=stats)
        partial = soft is not None and (time.time() - t0) >= soft
        return FolderResult("partial" if partial else "ok", models, stats=stats)
    except Exception as e:  # noqa: BLE001  (pycolmap raises RuntimeError for cancellation and mapper errors)
        stats["t_total"] = round(time.time() - t0, 2)
        if token.is_cancelled:
            rescued = read_models_from_dir(work / "sparse")
            if rescued:
                stats["n_models"] = len(rescued)
                return FolderResult("partial", rescued, message=f"cancelled; kept models on disk ({type(e).__name__})",
                                    stats=stats)
        return FolderResult("killed" if token.is_cancelled else "mapper_error",
                            message=f"{type(e).__name__}: {e}", stats=stats)
    finally:
        if timer:
            timer.cancel()


_LIVE: set = set()                                          # live mapper children (for the M7 watchdog / cleanup)
_LIVE_LOCK = threading.Lock()


def live_children() -> list:
    with _LIVE_LOCK:
        return [p for p in _LIVE if p.poll() is None]


def kill_children() -> int:
    """Kill every live mapper child started by run_in_subprocess. Returns how many were killed."""
    n = 0
    for p in live_children():
        try:
            p.kill()
            n += 1
        except OSError:
            pass
    return n


def _rescue_cmd(sparse_dir: Path, out: Path) -> list[str]:
    return [sys.executable, "-m", "imc.colmap_bridge", "--rescue", str(sparse_dir), "--out", str(out)]


def _rescue(work: Path, timeout_s: float = 10.0) -> list[dict]:
    """Read models the mapper left on disk, in a short child process so a truncated .bin cannot hang or crash the parent."""
    sparse = work / "run" / "sparse"
    if not sparse.is_dir():
        return []
    out = work / "rescue.json"
    try:
        out.unlink(missing_ok=True)
        subprocess.run(_rescue_cmd(sparse, out), cwd=str(ROOT), capture_output=True, timeout=timeout_s)
        if out.exists():
            return FolderResult.from_json(json.loads(out.read_text())).models
    except Exception:  # noqa: BLE001  (timeout, crash, unreadable result: nothing to rescue)
        pass
    return []


def run_in_subprocess(fm: FolderMatches, cfg: dict | None, workdir: str | Path, deadline_s: float | None = None,
                      on_spawn=None, grace_s: float = 60.0) -> FolderResult:
    """Run run_folder in a fresh child process. Never raises for child failures.

    The child gets `deadline_s` for its own (soft) cancellation; its clock starts after spawn, pycolmap import and npz
    load, so the parent waits `deadline_s + grace_s` before killing it. On a parent-side kill (or an external kill) the
    models the mapper already wrote to disk are rescued: status 'partial' if any, else 'killed' / 'mapper_error'.
    `on_spawn(proc)` is called with the Popen right after the start.
    """
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    npz, out, cfgp = work / "in.npz", work / "result.json", work / "cfg.json"
    if out.exists():
        out.unlink()
    shutil.rmtree(work / "run" / "sparse", ignore_errors=True)       # stale models must never be rescued as ours
    save_npz(fm, npz)
    cfgp.write_text(json.dumps({"cfg": default_cfg(cfg), "deadline_s": deadline_s}))
    cmd = [sys.executable, "-m", "imc.colmap_bridge", "--npz", str(npz), "--out", str(out),
           "--work", str(work / "run"), "--config", str(cfgp)]
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with _LIVE_LOCK:
        _LIVE.add(proc)
    try:
        if on_spawn is not None:
            on_spawn(proc)
        try:
            log_text, _ = proc.communicate(timeout=None if deadline_s is None else deadline_s + grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.communicate(timeout=10)
            except Exception:  # noqa: BLE001
                pass
            rescued = _rescue(work)
            stats = {"t_total": round(time.time() - t0, 2)}
            if rescued:
                stats["n_models"] = len(rescued)
                return FolderResult("partial", rescued, message=f"killed after {deadline_s}s + {grace_s}s grace; kept models on disk",
                                    stats=stats)
            return FolderResult("killed", message=f"killed after {deadline_s}s + {grace_s}s grace", stats=stats)
        if proc.returncode != 0 or not out.exists():
            rescued = _rescue(work)
            stats = {"t_total": round(time.time() - t0, 2)}
            if rescued:
                stats["n_models"] = len(rescued)
                return FolderResult("partial", rescued, message=f"child exit {proc.returncode}; kept models on disk", stats=stats)
            return FolderResult("mapper_error", message=f"child exit {proc.returncode}: {(log_text or '')[-500:]}", stats=stats)
        res = FolderResult.from_json(json.loads(out.read_text()))
        res.stats["t_wall"] = round(time.time() - t0, 2)
        return res
    finally:
        with _LIVE_LOCK:
            _LIVE.discard(proc)
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass


def _rescue_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescue", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = FolderResult("ok", read_models_from_dir(Path(a.rescue)))
    tmp = a.out + ".tmp"
    Path(tmp).write_text(json.dumps(res.to_json()))
    os.replace(tmp, a.out)
    return 0


def _child_main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--rescue" in argv:
        return _rescue_main(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    c = json.loads(Path(a.config).read_text())
    res = run_folder(load_npz(a.npz), c["cfg"], a.work, c.get("deadline_s"))
    tmp = a.out + ".tmp"
    Path(tmp).write_text(json.dumps(res.to_json()))
    os.replace(tmp, a.out)                                   # atomic: the parent never reads a partial file
    return 0


if __name__ == "__main__":
    sys.exit(_child_main())
