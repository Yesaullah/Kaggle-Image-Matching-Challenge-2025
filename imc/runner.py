"""M7 orchestrator: match -> pipelined per-folder mapping -> safe CSV, all under one Deadline.

Guarantees (see PLAN M7): a valid submission exists from the start (SafeSubmission); every phase is wrapped; a watchdog
thread finalizes the CSV at `final_write_at` and calls the exit function (os._exit) at `hard_exit_at`, independent of the
main thread; `run_pipeline` never raises and always writes run_report.json.

M11 upgrade pass (config block `upgrade:`, off by default): after phase-1 matching, folders are re-matched at
`upgrade.n_kp` keypoints, weakest first, and remapped while the time guard allows; see docs/M11.md.

Everything model-related is injectable (`match_fn`, `map_fn`, `assemble_fn`, `ready_fn`, `exit_fn` and the
`upgrade_*_fn` trio) so tests run without GPU or pycolmap.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import os
import queue
import shutil
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import colmap_bridge as cb
from . import matching
from . import upgrade as upg
from .assign import models_to_assignment, rows_for_dataset
from .guard import PHASES, Deadline
from .isolate import child_cmd, run_isolated  # noqa: F401  (re-exported for the notebook)
from .log import get_logger
from .safe_csv import SafeSubmission

log = get_logger(__name__)


@dataclass
class RunConfig:
    tag: str = "main"
    backend: str = "flexglue"
    backend_kwargs: dict = field(default_factory=dict)
    devices: list | None = None
    colmap: dict = field(default_factory=dict)
    n_cheap: int = 4096
    chunk_pairs: int = 64
    min_covisibility: float = 0.5
    map_slots: int = 2
    per_image_s: float = 6.0            # mapper cap = max(map_floor_s, per_image_s * n_images ** map_exponent)
    map_exponent: float = 1.0           # >1 for superlinear mapper time; 1.0 keeps the plain per-image cap
    map_floor_s: float = 120.0          # ... but at least this
    map_min_s: float = 5.0              # less time than this left -> skipped_time
    grace_s: float = 30.0               # after cheap_end: wait this long before pool.shutdown_now
    map_wait_grace_s: float = 30.0      # after map_end: wait this long for mapper threads, then abandon them
    poll_s: float = 1.0
    exit_grace_s: float = 30.0          # os._exit only this long after hard_exit_at (last resort)
    kill_grace_s: float = 5.0           # pool.shutdown_now grace used by the watchdog / final cleanup
    child_grace_s: float = 20.0         # run_in_subprocess parent grace (clamped below map_wait_grace_s)
    join_s: float = 20.0                # final cleanup waits this long for mapper threads (>= rescue timeout 10 s + 5)
    # --- optional behaviours, all OFF by default ---
    match_order: str = "priority"       # "folder": smallest folder first, then priority (shards complete folder by folder)
    map_cap_mode: str = "plain"         # "fair": share the remaining map time by n**map_exponent weights
    map_threads_auto: bool = False      # COLMAP num_threads = max(1, cores // map_slots)
    upgrade: dict = field(default_factory=dict)   # M11 `upgrade:` block; missing keys come from upgrade.DEFAULTS

    def upgrade_cfg(self) -> dict:
        return {**upg.DEFAULTS, **(self.upgrade or {})}

    def map_cap(self, n_images: int) -> float:
        return max(self.map_floor_s, self.per_image_s * float(n_images) ** self.map_exponent)

    def fair_cap(self, n_images: int, pending_n: list[int], remaining_s: float) -> float:
        """cap_i = max(floor, slots * remaining * w_i / sum(w_pending)), w = n ** map_exponent (pending includes this one)."""
        w = float(n_images) ** self.map_exponent
        tot = sum(float(k) ** self.map_exponent for k in pending_n) or w or 1.0
        return max(self.map_floor_s, max(1, self.map_slots) * max(0.0, remaining_s) * w / tot)

    def colmap_cfg(self) -> dict:
        c = dict(self.colmap)
        if self.map_threads_auto:
            c["num_threads"] = max(1, (os.cpu_count() or 1) // max(1, self.map_slots))
        return c

    def child_grace(self) -> float:
        return max(0.0, min(self.child_grace_s, self.map_wait_grace_s * 2 / 3))

    @classmethod
    def from_cfg(cls, cfg: dict, **over) -> "RunConfig":
        """Reads `pipeline.n_cheap/workers.chunk_pairs`, `colmap`, runner keys from the `guard:` block and `upgrade:`.

        An `upgrade` override (rc-json) is merged into the config block key by key, not substituted for it.
        """
        pc, g = cfg.get("pipeline", {}), cfg.get("guard", {}) or {}
        kw = {"n_cheap": int(pc.get("n_cheap", 4096)), "chunk_pairs": int(pc.get("workers", {}).get("chunk_pairs", 64)),
              "colmap": dict(cfg.get("colmap", {}) or {})}
        for k in ("min_covisibility", "map_slots", "per_image_s", "map_exponent", "exit_grace_s", "kill_grace_s", "map_floor_s", "map_min_s", "grace_s",
                  "map_wait_grace_s", "poll_s", "child_grace_s", "join_s", "match_order", "map_cap_mode", "map_threads_auto"):
            if k in g:
                kw[k] = g[k]
        up = {**(cfg.get("upgrade") or {}), **(over.pop("upgrade", None) or {})}
        if up:
            kw["upgrade"] = up
        kw.update(over)
        return cls(**kw)


def default_match_fn(handles: dict, rc: RunConfig) -> Callable:
    """match_all equivalent that exposes its WorkerPool via pool_ref (so a watchdog can shutdown_now it)."""
    from .workers import WorkerPool

    def match_fn(handles_: dict, stop_event, pool_ref: dict) -> dict:
        t0 = time.time()
        chunks, total = matching.plan_chunks(handles_, rc.tag, rc.chunk_pairs, order=rc.match_order)
        stopped = False
        res: dict = {}
        if chunks:
            kw = {"backend": rc.backend, "n_cheap": rc.n_cheap, "tag": rc.tag, **rc.backend_kwargs}
            with WorkerPool("imc.matching:make_engine", kw, rc.devices) as pool:
                pool_ref["pool"] = pool
                pool.start()
                res, stopped = pool.extract(chunks, stop_event, matching.MatchJob(rc.tag))
        # no consolidate here: the assemble path is the single owner of the per-folder store
        return {"pairs_total": total, "chunks_planned": len(chunks), "chunks_run": len(res),
                "chunks_failed": sum(1 for v in res.values() if v == "failed"), "stopped": stopped,
                "wall_s": time.time() - t0}

    return match_fn


_CONSOLIDATE_LOCKS: dict = {}
_CONSOLIDATE_GUARD = threading.Lock()


def _folder_lock(folder) -> threading.Lock:
    with _CONSOLIDATE_GUARD:
        return _CONSOLIDATE_LOCKS.setdefault(str(folder), threading.Lock())


def default_assemble_fn(rc: RunConfig) -> Callable:
    def assemble_fn(folder, min_covisibility: float):
        with _folder_lock(folder):                                   # one writer per folder store
            matching.consolidate(folder, rc.tag, n_cheap=rc.n_cheap)  # store may not exist yet when pipelining
            return matching.assemble(folder, rc.tag, min_covisibility=min_covisibility)

    return assemble_fn


def default_ready_fn(rc: RunConfig) -> Callable:
    def ready_fn(handle) -> bool:
        try:
            chunks, _ = matching.plan_chunks({"x": handle}, rc.tag, rc.chunk_pairs)
            return not chunks
        except Exception:  # noqa: BLE001  pairs not saved yet etc.
            return False

    return ready_fn


# ---------------------------------------------------------------- M11 upgrade defaults

def default_upgrade_select_fn(rc: RunConfig) -> Callable:
    """select_fn(handle) -> {"pair_ids": ranked pair ids to re-match, "strength": mean kept base matches per image}."""
    def select_fn(handle) -> dict:
        u = rc.upgrade_cfg()
        with _folder_lock(handle.folder):                             # the cheap mapper may not have built the store yet
            matching.consolidate(handle.folder, rc.tag, n_cheap=rc.n_cheap)
            ids = upg.select_pairs(handle.folder, rc.tag, rc.min_covisibility, float(u["frac"]), u["rule"])
            store = matching.load_store(handle.folder, rc.tag)
        kept = upg.kept_pairs(store, rc.min_covisibility)
        n = len(handle.manifest()["images"])
        return {"pair_ids": ids, "strength": 2.0 * float(store["count"][kept].sum()) / max(n, 1)}

    return select_fn


class UpgradeMatcher:
    """Default upgrade matching: one WorkerPool (n_cheap = upgrade.n_kp, tag = upgrade.tag) for the whole phase.

    matcher(handle, pair_ids, stop_event, pool_ref) -> dict with "pairs_matched" and "stopped". `dead` means the pool
    cannot take more work, so the runner ends the upgrade phase.
    """

    def __init__(self, rc: RunConfig):
        self.rc, self.pool, self.dead = rc, None, False

    def __call__(self, handle, pair_ids, stop_event, pool_ref: dict) -> dict:
        from .workers import WorkerPool

        rc, u = self.rc, self.rc.upgrade_cfg()
        tag, n_kp, d = u["tag"], int(u["n_kp"]), handle.dataset
        t0 = time.time()
        chunks, _ = matching.plan_chunks({d: handle}, tag, rc.chunk_pairs, subset={d: pair_ids}, order="given")
        res: dict = {}
        stopped = bool(chunks) and stop_event.is_set()
        if chunks and not stopped:
            try:
                if self.pool is None:
                    kw = {"backend": rc.backend, **rc.backend_kwargs, "n_cheap": n_kp, "tag": tag}
                    self.pool = WorkerPool("imc.matching:make_engine", kw, rc.devices)
                    pool_ref["pool"] = self.pool                  # before start(): the watchdog can shut it down
                    self.pool.start()
                res, stopped = self.pool.extract(chunks, stop_event, matching.MatchJob(tag))
            except BaseException:
                self.dead = True
                raise
            self.dead = self.pool.shutdown_requested or all(s.dead for s in self.pool.slots)
        with _folder_lock(handle.folder):
            matching.consolidate(handle.folder, tag, n_cheap=n_kp)
            status = matching.load_store(handle.folder, tag)["status"]
        ids = np.asarray(pair_ids, np.int64)
        return {"pairs_matched": int((status[ids] == matching.OK).sum()), "stopped": stopped,
                "chunks_planned": len(chunks), "chunks_run": len(res),
                "chunks_failed": sum(1 for v in res.values() if v == "failed"), "wall_s": round(time.time() - t0, 2)}

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()


def default_upgrade_assemble_fn(rc: RunConfig) -> Callable:
    def assemble_fn(folder, min_covisibility: float):
        u = rc.upgrade_cfg()
        with _folder_lock(folder):
            matching.consolidate(folder, u["tag"], n_cheap=int(u["n_kp"]))
            return upg.assemble_upgraded(folder, rc.tag, u["tag"], min_covisibility, n_kp=int(u["n_kp"]))

    return assemble_fn


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def _flush_logs() -> None:
    for h in list(logging.root.handlers):
        try:
            h.flush()
        except Exception:  # noqa: BLE001
            pass
    for s in (sys.stdout, sys.stderr):
        try:
            s.flush()
        except Exception:  # noqa: BLE001
            pass


def run_pipeline(handles: dict, cfg: dict, deadline: Deadline, safe: SafeSubmission, out_dir, *,
                 rc: RunConfig | None = None, match_fn: Callable | None = None, map_fn: Callable | None = None,
                 assemble_fn: Callable | None = None, ready_fn: Callable | None = None,
                 exit_fn: Callable[[int], None] = os._exit, upgrade_select_fn: Callable | None = None,
                 upgrade_match_fn: Callable | None = None, upgrade_assemble_fn: Callable | None = None) -> dict:
    """Run all phases. Returns {"ok": csv valid, "report": {...}, "report_path": str}. Never raises."""
    out_dir = Path(out_dir)
    rc = rc or RunConfig.from_cfg(cfg)
    report: dict = {"phases": {}, "folders": {}, "events": [], "match": None,
                    "deadline": {p: round(deadline.at(p) - deadline.start, 2) for p in PHASES}}
    rep_lock, csv_lock = threading.Lock(), threading.Lock()
    done = threading.Event()
    closed = threading.Event()                   # set under csv_lock once the final CSV is being written
    report_path = out_dir / "run_report.json"
    pool_ref: dict = {"pool": None}
    up = rc.upgrade_cfg()
    up_on = bool(up["enabled"])
    if up_on:
        report["upgrade"] = {"enabled": True, "status": "not_started", "reason": None, "config": dict(up),
                             "order": [], "folders": {}}

    def event(name: str, **kw) -> None:
        with rep_lock:
            report["events"].append({"t": round(deadline.elapsed(), 2), "event": name, **kw})
        log.info("event %s %s", name, kw or "")

    def upd(info: dict, **kw) -> None:
        with rep_lock:
            info.update(kw)

    def write_report() -> None:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            with rep_lock:
                snap = copy.deepcopy(report)     # mapper threads keep mutating info dicts; serialise a private copy
            _atomic_json(report_path, snap)
        except Exception as e:  # noqa: BLE001
            log.warning("run_report write failed: %s: %s", type(e).__name__, e)

    def finalize(tag: str) -> bool:
        got = csv_lock.acquire(timeout=5)
        try:
            ok = safe.finalize()
        except Exception as e:  # noqa: BLE001
            log.error("finalize failed: %s: %s", type(e).__name__, e)
            ok = False
        finally:
            if got:
                csv_lock.release()
        event("finalize", by=tag, ok=ok, locked=got)
        return ok

    def hard_stop(tag: str) -> None:
        """Unblock the main thread without exiting: stop the worker pool and kill every live mapper child."""
        pool = pool_ref.get("pool")
        if pool is not None:
            try:
                pool.shutdown_now(rc.kill_grace_s)
            except Exception as e:  # noqa: BLE001
                log.warning("hard_stop: shutdown_now failed: %s: %s", type(e).__name__, e)
        n = cb.kill_children()
        event("hard_stop", by=tag, killed_children=n, pool=pool is not None)

    def watchdog() -> None:
        stage = 0                      # 1: final_write done, 2: hard_exit_at done
        while not done.wait(0.05):
            try:
                if stage == 0 and deadline.expired("final_write_at"):
                    stage = 1
                    finalize("watchdog")
                    hard_stop("final_write_at")
                if stage == 1 and deadline.expired("hard_exit_at"):
                    stage = 2
                    finalize("watchdog")
                    hard_stop("hard_exit_at")
                if stage == 2 and deadline.remaining("hard_exit_at") <= -rc.exit_grace_s:
                    event("hard_exit")
                    with rep_lock:
                        report["hard_exit"] = True
                    write_report()
                    _flush_logs()
                    exit_fn(0)
                    return
            except Exception:  # noqa: BLE001
                log.exception("watchdog iteration failed; continuing")

    wd = threading.Thread(target=watchdog, name="imc-watchdog", daemon=True)
    wd.start()

    match_fn = match_fn or default_match_fn(handles, rc)
    assemble_fn = assemble_fn or default_assemble_fn(rc)
    ready_fn = ready_fn or default_ready_fn(rc)
    up_assemble_fn = upgrade_assemble_fn or default_upgrade_assemble_fn(rc)
    if map_fn is None:
        def map_fn(fm, workdir, deadline_s):  # noqa: F811
            return cb.run_in_subprocess(fm, rc.colmap_cfg(), workdir, deadline_s, grace_s=rc.child_grace())
    min_size = cb.default_cfg(rc.colmap)["mapper"]["min_model_size"]

    sample: dict[str, list[dict]] = {}
    try:
        with open(safe.sample_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sample.setdefault(r["dataset"], []).append(r)
    except Exception as e:  # noqa: BLE001
        event("sample_read_failed", error=f"{type(e).__name__}: {e}")

    def phase(name: str, fn) -> None:
        t0 = time.time()
        err = None
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            log.error("phase %s failed: %s\n%s", name, err, traceback.format_exc())
            event("phase_error", phase=name, error=err)
        with rep_lock:
            report["phases"][name] = {"wall_s": round(time.time() - t0, 2), "error": err}

    stop_event = threading.Event()
    order = sorted(handles, key=lambda d: (len(handles[d].manifest()["images"]), d))

    # ------------------------------------------------------------ phase 1: matching (own thread so it can be abandoned)
    match_box: dict = {}

    def match_thread() -> None:
        try:
            match_box["info"] = match_fn(handles, stop_event, pool_ref)
        except Exception as e:  # noqa: BLE001
            match_box["error"] = f"{type(e).__name__}: {e}"
            log.error("match_fn failed: %s\n%s", match_box["error"], traceback.format_exc())
        finally:
            match_box["done"] = True

    # ------------------------------------------------------------ phase 2: mapping workers
    todo: "queue.Queue[str | tuple | None]" = queue.Queue()   # str: cheap-pass job, ("remap", d): upgrade, None: exit
    finished: set[str] = set()
    submitted: set[str] = set()
    started: set[str] = set()
    cheap_done = {d: threading.Event() for d in order}
    cheap_t0: dict[str, float] = {}
    remap_queued: list[str] = []
    remap_t0: dict[str, float] = {}
    up_finished: set[str] = set()

    def n_images(d: str) -> int:
        return len(handles[d].manifest()["images"])

    def cap_for(d: str, n: int) -> float:
        if rc.map_cap_mode == "fair":
            with rep_lock:
                started.add(d)
                pend = [len(handles[k].manifest()["images"]) for k in order if k not in started] + [n]
            return rc.fair_cap(n, pend, deadline.remaining("map_end"))
        return rc.map_cap(n)

    def map_one(d: str) -> None:
        h = handles[d]
        n = len(h.manifest()["images"])
        info: dict = {"images": n, "status": "pending"}
        with rep_lock:
            report["folders"][d] = info
        t0 = cheap_t0[d] = time.time()
        try:
            cap = cap_for(d, n)
            dl = deadline.slice(cap, "map_end", rc.map_floor_s)
            if deadline.expired("map_end") or dl < rc.map_min_s:
                upd(info, status="skipped_time")
                return
            upd(info, deadline_s=round(dl, 1))
            fm = assemble_fn(h.folder, rc.min_covisibility)
            dl = deadline.slice(cap, "map_end", rc.map_floor_s)   # assemble took time: recompute
            if deadline.expired("map_end") or dl < rc.map_min_s:
                upd(info, status="skipped_time")
                return
            upd(info, deadline_s=round(dl, 1))
            with csv_lock:                                # last check before a mapper child may be spawned
                if closed.is_set():
                    upd(info, status="skipped_closed")
                    return
            res = map_fn(fm, out_dir / f"work_{d}", dl)
            asg = models_to_assignment(res.models, min_size)
            upd(info, status=res.status, message=(res.message or "")[-300:], stats=res.stats,
                models=sorted((len(m) for m in res.models), reverse=True), registered=len(asg),
                killed=res.status == "killed")
            if res.status in ("killed", "mapper_error", "stage_error", "invalid") or not asg:
                return                                    # keep fallback rows
            rows = rows_for_dataset(sample.get(d, []), asg)
            with csv_lock:
                if closed.is_set() or deadline.expired("final_write_at"):
                    upd(info, replaced=False, late_dropped=True)
                else:
                    upd(info, replaced=safe.replace_folder(d, rows))
        except Exception as e:  # noqa: BLE001
            upd(info, status="stage_error", message=f"{type(e).__name__}: {e}",
                traceback=traceback.format_exc()[-1500:], killed=False)
        finally:
            upd(info, wall_s=round(time.time() - t0, 1))
            finished.add(d)
            cheap_done[d].set()

    # ------------------------------------------------------------ M11 upgrade: remap job (runs on a mapper thread)
    def remap_cap(n: int) -> float:
        """Longest a remap may run before it is killed (also clipped to map_end)."""
        return max(float(up["map_floor_s"]), float(up["per_image_s"]) * n)

    def remap_est(n: int) -> float:
        """Expected remap time: what admission and the pending-work figure charge."""
        return max(float(up["map_floor_s"]), float(up["est_per_image_s"]) * n)

    def pending_map_s() -> float:
        """Estimated mapper seconds still owed: unfinished cheap-pass jobs plus queued or running remaps."""
        now = time.time()
        jobs = [(d, float(up["est_cheap_s_per_image"]) * n_images(d), cheap_t0) for d in order if d not in finished]
        jobs += [(d, remap_est(n_images(d)), remap_t0) for d in list(remap_queued) if d not in up_finished]
        return sum(max(0.0, est - (now - since[d])) if d in since else est for d, est, since in jobs)

    def remap_one(d: str) -> None:
        h, info = handles[d], report["upgrade"]["folders"][d]
        t0 = time.time()
        try:
            # with map_slots > 1 the cheap job of this folder may still be running: it must land first
            if not cheap_done[d].wait(max(0.0, deadline.remaining("map_end") + rc.map_wait_grace_s)):
                upd(info, map_status="skipped_cheap_unfinished")
                return
            t0 = remap_t0[d] = time.time()
            cap = remap_cap(n_images(d))

            def budget() -> float | None:
                dl = deadline.slice(cap, "map_end", float(up["map_floor_s"]))
                if deadline.expired("map_end") or dl < rc.map_min_s:
                    upd(info, map_status="skipped_time")
                    return None
                upd(info, map_deadline_s=round(dl, 1))
                return dl

            with csv_lock:
                upd(info, registered_before=safe.registered(d), replaced=False)
            if budget() is None:
                return
            upd(info, map_status="running")
            fm = up_assemble_fn(h.folder, rc.min_covisibility)
            dl = budget()                                      # assemble took time: recompute
            if dl is None:
                return
            with csv_lock:
                if closed.is_set():
                    upd(info, map_status="skipped_closed")
                    return
            res = map_fn(fm, out_dir / f"work_up_{d}", dl)
            asg = models_to_assignment(res.models, min_size)
            upd(info, map_status=res.status, message=(res.message or "")[-300:], stats=res.stats,
                models=sorted((len(m) for m in res.models), reverse=True), registered_after=len(asg))
            if res.status in ("killed", "mapper_error", "stage_error", "invalid") or not asg:
                return                                         # keep the cheap-pass rows
            rows = rows_for_dataset(sample.get(d, []), asg)
            with csv_lock:
                if closed.is_set() or deadline.expired("final_write_at"):
                    upd(info, late_dropped=True)
                else:
                    before = safe.registered(d)
                    ok = safe.replace_folder(d, rows, min_ratio=float(up["min_registered_frac"]),
                                             min_gain=int(up.get("min_registered_gain", 0)))
                    upd(info, registered_before=before, replaced=ok)
        except Exception as e:  # noqa: BLE001
            upd(info, map_status="stage_error", message=f"{type(e).__name__}: {e}",
                traceback=traceback.format_exc()[-1500:])
        finally:
            upd(info, map_s=round(time.time() - t0, 1))
            shutil.rmtree(out_dir / f"work_up_{d}", ignore_errors=True)   # result is in memory; 10k databases are large
            up_finished.add(d)

    def map_worker() -> None:
        while True:
            d = todo.get()
            if d is None:
                return
            if isinstance(d, tuple):
                remap_one(d[1])
            else:
                map_one(d)

    workers = [threading.Thread(target=map_worker, name=f"imc-map{k}", daemon=True) for k in range(max(1, rc.map_slots))]

    def submit(d: str) -> None:
        if d not in submitted:
            submitted.add(d)
            todo.put(d)

    def run_match_and_pipeline() -> None:
        for w in workers:
            w.start()
        mt = threading.Thread(target=match_thread, name="imc-match", daemon=True)
        mt.start()
        shut = False
        while not match_box.get("done"):
            for d in order:
                if d not in submitted and not stop_event.is_set():
                    try:
                        if ready_fn(handles[d]):
                            event("folder_ready", dataset=d)
                            submit(d)
                    except Exception:  # noqa: BLE001
                        pass
            if deadline.expired("cheap_end") and not stop_event.is_set():
                stop_event.set()
                event("stop_event_set")
            if stop_event.is_set():
                over = -deadline.remaining("cheap_end")
                pool = pool_ref.get("pool")
                if over > rc.grace_s and pool is not None and not shut:
                    shut = True
                    event("shutdown_now")
                    try:
                        pool.shutdown_now(rc.grace_s)
                    except Exception as e:  # noqa: BLE001
                        event("shutdown_now_failed", error=f"{type(e).__name__}: {e}")
                if over > 2 * rc.grace_s + 5:
                    event("match_abandoned")
                    match_box["abandoned"] = True
                    break
            mt.join(rc.poll_s)
        with rep_lock:
            report["match"] = match_box.get("info")
            if "error" in match_box:
                report["match_error"] = match_box["error"]
        if "error" in match_box:
            event("match_error", error=match_box["error"])

    # ------------------------------------------------------------ M11 upgrade: matching driver (main thread)
    def upgrade_block_reason() -> str | None:
        if match_box.get("abandoned") or not match_box.get("done"):
            return "match_abandoned"
        if "error" in match_box:
            return "match_failed"
        info = match_box.get("info")
        if isinstance(info, dict) and info.get("stopped"):
            return "match_stopped"
        if up["tag"] == rc.tag:
            return "tag_collision"                             # would overwrite the base shards
        return None

    def upgrade_folder(d: str, ids, matcher) -> bool:
        """Admit, match and queue the remap of one folder. False ends the upgrade phase."""
        info = report["upgrade"]["folders"][d]
        if deadline.expired("cheap_end"):
            upd(info, decision="skipped_cheap_end")
            return True
        match_s = len(ids) / max(float(up["pairs_per_s"]), 1e-9)
        remap_s, pend, margin = remap_est(info["images"]), pending_map_s(), float(up["margin_s"])
        need, left = match_s + remap_s + pend + margin, deadline.remaining("map_end")
        upd(info, estimate={"match_s": round(match_s, 1), "remap_s": round(remap_s, 1), "pending_map_s": round(pend, 1),
                            "margin_s": margin, "need_s": round(need, 1), "left_s": round(left, 1)})
        if need > left:
            upd(info, decision="skipped_time")
            return True                                        # a smaller folder may still fit
        upd(info, decision="admitted")
        event("upgrade_admitted", dataset=d, pairs=len(ids))
        # stop early enough to leave room for this remap and the mapping already owed
        stop_at = min(deadline.at("cheap_end"), deadline.at("map_end") - remap_s - pend - margin)
        stop, box = threading.Event(), {}

        def work() -> None:
            try:
                box["info"] = matcher(handles[d], ids, stop, pool_ref)
            except Exception as e:  # noqa: BLE001
                box["error"] = f"{type(e).__name__}: {e}"
                log.error("upgrade match of %s failed: %s\n%s", d, box["error"], traceback.format_exc())
            finally:
                box["done"] = True

        t0 = time.time()
        th = threading.Thread(target=work, name="imc-upgrade-match", daemon=True)
        th.start()
        shut = False
        while not box.get("done"):
            over = time.time() - stop_at
            if over >= 0 and not stop.is_set():
                stop.set()
                event("upgrade_stop", dataset=d)
            pool = pool_ref.get("pool")
            if over > rc.grace_s and pool is not None and not shut:
                shut = True
                event("upgrade_shutdown_now", dataset=d)
                try:
                    pool.shutdown_now(rc.grace_s)
                except Exception as e:  # noqa: BLE001
                    event("shutdown_now_failed", error=f"{type(e).__name__}: {e}")
            if over > 3 * rc.grace_s + 5:   # longer than phase 1: after a shutdown the store is still consolidated
                break
            th.join(rc.poll_s if over >= 0 else max(0.01, min(rc.poll_s, -over)))
        upd(info, match_s=round(time.time() - t0, 1))
        if not box.get("done"):
            event("upgrade_match_abandoned", dataset=d)
            upd(info, match_status="abandoned")
            return False
        alive = not shut and not getattr(matcher, "dead", False)
        if "error" in box:
            upd(info, match_status="failed", message=box["error"][-300:])
            return alive
        res = box.get("info") or {}
        matched, stopped = int(res.get("pairs_matched", 0)), bool(res.get("stopped"))
        upd(info, match_status="stopped" if stopped else "ok", matched_pairs=matched, match=res)
        if matched <= 0:
            upd(info, map_status="skipped_no_matches")
        elif stopped and deadline.remaining("map_end") - pending_map_s() < remap_s:
            upd(info, map_status="skipped_time")
        else:
            upd(info, map_status="queued")
            remap_queued.append(d)
            todo.put(("remap", d))
        return alive

    def run_upgrade() -> None:
        urep = report["upgrade"]
        for d in order:
            submit(d)                       # every cheap-pass job is queued ahead of any remap (one FIFO queue)
        reason = upgrade_block_reason()
        if reason:
            upd(urep, status="skipped", reason=reason)
            event("upgrade_skipped", reason=reason)
            return
        upd(urep, status="running")
        pool_ref["pool"] = None             # the phase-1 pool is closed
        matcher = None
        abandoned = False
        try:
            select = upgrade_select_fn or default_upgrade_select_fn(rc)
            matcher = upgrade_match_fn or UpgradeMatcher(rc)
            plans = []
            for d in order:
                info: dict = {"images": n_images(d), "decision": "pending"}
                with rep_lock:
                    urep["folders"][d] = info
                if deadline.expired("cheap_end"):
                    upd(info, decision="skipped_cheap_end")
                    continue
                try:
                    sel = select(handles[d])
                    ids, strength = np.asarray(sel["pair_ids"], np.int64), float(sel["strength"])
                except Exception as e:  # noqa: BLE001
                    upd(info, decision="select_failed", message=f"{type(e).__name__}: {e}"[-300:])
                    continue
                upd(info, selected_pairs=int(len(ids)), strength=round(strength, 2))
                if not len(ids):
                    upd(info, decision="no_pairs")
                    continue
                plans.append((strength, info["images"], d, ids))
            plans.sort(key=lambda p: p[:3])  # weakest folder first (fewest kept base matches per image)
            upd(urep, order=[p[2] for p in plans])
            for _, _, d, ids in plans:
                if not upgrade_folder(d, ids, matcher):
                    abandoned = urep["folders"][d].get("match_status") == "abandoned"
                    upd(urep, reason=f"ended_at:{d}")
                    break
            for info in urep["folders"].values():
                if info["decision"] == "pending":
                    upd(info, decision="not_reached")
            upd(urep, status="done")
        except Exception:
            upd(urep, status="error")
            raise
        finally:
            close = getattr(matcher, "close", None)
            if close is not None and not abandoned:             # frees the GPUs; an abandoned pool was shut down above
                try:
                    close()
                except Exception as e:  # noqa: BLE001
                    event("upgrade_close_failed", error=f"{type(e).__name__}: {e}")

    def finish_mapping() -> None:
        for d in order:
            submit(d)
        for _ in workers:
            todo.put(None)
        t_abandon = deadline.at("map_end") + rc.map_wait_grace_s
        while len(finished) < len(order) or len(up_finished) < len(remap_queued):
            if time.time() > t_abandon:
                extra = {"remaps": [d for d in remap_queued if d not in up_finished]} if up_on else {}
                event("map_abandoned", folders=[d for d in order if d not in finished], **extra)
                break
            time.sleep(min(0.05, rc.poll_s))
        with rep_lock:
            for d in remap_queued:
                if d not in up_finished:
                    report["upgrade"]["folders"][d]["map_status"] = "abandoned" if d in remap_t0 else "not_started"
            for d in order:
                if d not in finished:
                    report["folders"].setdefault(d, {"images": len(handles[d].manifest()["images"])})
                    if report["folders"][d].get("status") in (None, "pending"):
                        report["folders"][d]["status"] = "abandoned" if d in submitted else "not_started"

    result_ok = False
    try:
        phase("match", run_match_and_pipeline)
        stop_event.set()                                   # matching is over either way
        if up_on:
            phase("upgrade", run_upgrade)                  # cheap-pass mapping keeps running meanwhile
        phase("map", finish_mapping)
    except Exception as e:  # noqa: BLE001
        event("runner_error", error=f"{type(e).__name__}: {e}")
    finally:
        try:
            hard_stop("main_finally")                      # no live pool worker or mapper child may outlive run_pipeline
            t_join = time.time() + rc.join_s
            for w in workers:
                if w.is_alive():
                    w.join(max(0.0, t_join - time.time()))
            if csv_lock.acquire(timeout=5):
                closed.set()
                csv_lock.release()
            else:
                closed.set()
            cb.kill_children()                             # a thread that slipped past the closed check
        except Exception as e:  # noqa: BLE001
            closed.set()
            log.warning("final cleanup failed: %s: %s", type(e).__name__, e)
        result_ok = finalize("main")
        with rep_lock:
            report["ok"] = result_ok
            report["total_s"] = round(deadline.elapsed(), 2)
        write_report()
        _flush_logs()
        done.set()                                         # last: the watchdog covers the finalize above
    return {"ok": result_ok, "report": report, "report_path": str(report_path)}


# ---------------------------------------------------------------- child entry point (python -m imc.runner)

def child_main(argv: list[str] | None = None) -> int:
    """Runner as a child process (started by imc.isolate.run_isolated).

    Arguments: --config YAML, --out DIR (submission.csv and run_report.json go here), --start TS (the notebook's true
    start, epoch seconds), --handles JSON ({dataset: folder} of prepared cache folders: M4 outputs), --sample CSV,
    --rc-json optional JSON of RunConfig overrides (backend, backend_kwargs such as the FlexGlue weights path, devices...).
    The watchdog's os._exit is only here, in the child. The handles must already be prepared (extraction and pairs done
    by the notebook cell, or by a future child step).
    """
    from .config import load_config
    from .pipeline import FolderHandle

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--handles", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--rc-json")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    deadline = Deadline.from_cfg(cfg.get("guard"), start=a.start)
    spec = json.loads(Path(a.handles).read_text())
    handles = {d: FolderHandle(d, Path(f)) for d, f in spec.items()}
    over = json.loads(Path(a.rc_json).read_text()) if a.rc_json else {}
    out = Path(a.out)
    safe = SafeSubmission(a.sample, out / "submission.csv")
    kw: dict = {}
    hooks = os.environ.get("IMC_RUNNER_HOOKS")          # "module:function" returning run_pipeline kwargs; used by tests only
    if hooks:
        import importlib
        mod, fn = hooks.split(":")
        kw = getattr(importlib.import_module(mod), fn)(handles, out)
    res = run_pipeline(handles, cfg, deadline, safe, out, rc=RunConfig.from_cfg(cfg, **over), **kw)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    code = child_main()
    _flush_logs()
    os._exit(code)                                       # child only: never wait on stray non-daemon threads
