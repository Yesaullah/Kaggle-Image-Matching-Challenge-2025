"""Persistent spawned extraction workers, one per device (plan D6). Torch is never imported at module import.

Extractor protocol: an object with `fingerprint_inputs() -> dict` and `__call__(rgb uint8 HxWx3) -> dict`
with keys kp (N,2) float32 original-res corner convention sorted by score desc, scores (N,) float32,
desc (256,64,64) float16 | None, glob (D,) float32 | None. The factory is an importable dotted path
("pkg.mod:func" or "pkg.mod.func") plus kwargs, so it pickles under 'spawn'.

The parent dispatches one chunk at a time per worker (dynamic balancing, exact knowledge of what is in
flight). Workers write results to the cache; the parent only receives status messages. A dead worker is
respawned; its unfinished images are re-queued once as single-image chunks, and an image that kills a
worker a second time is marked failed (0 keypoints, flagged in the cache so a later run retries it).
There is no per-chunk timeout; the hard deadline is `shutdown_now(grace_s)`, called from a watchdog thread: it kills
the workers, extract() returns promptly with stopped=True, and `pool.unfinished` lists the chunks that did not complete.
"""
from __future__ import annotations

import hashlib
import importlib
import itertools
import multiprocessing as mp
import os
import queue
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import cache
from .folders import read_rgb
from .log import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------- devices and stub

def count_cuda_devices() -> int:
    """Number of CUDA devices; 0 if torch is missing or CUDA is unavailable. Torch is imported lazily."""
    try:
        import torch
        return int(torch.cuda.device_count())
    except Exception:
        return 0


def default_devices() -> list:
    """[0, 1, ...] for the visible GPUs, else [None] (one CPU worker)."""
    n = count_cuda_devices()
    return list(range(n)) if n else [None]


class StubExtractor:
    """Torch-free fake extractor for tests: output is a deterministic function of the image pixels."""

    def __init__(self, n_kp: int = 200, glob_dim: int = 32, desc_shape: tuple | None = (256, 64, 64), delay: float = 0.0):
        self.n_kp, self.glob_dim, self.delay = int(n_kp), int(glob_dim), float(delay)
        self.desc_shape = tuple(desc_shape) if desc_shape else None

    def fingerprint_inputs(self) -> dict:
        return {"name": "stub", "n_kp": self.n_kp, "glob_dim": self.glob_dim, "desc_shape": self.desc_shape}

    @staticmethod
    def image_key(rgb: np.ndarray) -> str:
        return hashlib.sha1(np.ascontiguousarray(rgb).tobytes()).hexdigest()

    def __call__(self, rgb: np.ndarray) -> dict:
        if self.delay:
            time.sleep(self.delay)
        h, w = rgb.shape[:2]
        rng = np.random.default_rng(int(self.image_key(rgb)[:16], 16))
        kp = (rng.random((self.n_kp, 2)) * np.array([w, h])).astype(np.float32)
        scores = np.sort(rng.random(self.n_kp).astype(np.float32) + 0.01)[::-1].copy()
        desc = rng.random(self.desc_shape).astype(np.float16) if self.desc_shape else None
        g = rng.normal(size=self.glob_dim).astype(np.float32)
        return {"kp": kp, "scores": scores, "desc": desc, "glob": g / np.linalg.norm(g)}


# ---------------------------------------------------------------- child process

def _import_factory(path: str):
    mod, _, attr = path.replace(":", ".").rpartition(".")
    return getattr(importlib.import_module(mod), attr)


def _decode(path):
    try:
        return read_rgb(path), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _run_chunk(ext, folder: str, image_dir: str, items: list) -> list:
    """Process one chunk; returns [(i, status, n_kp, seconds, message)]. Decode runs one image ahead."""
    res, todo = [], []
    for i, name in items:
        if cache.is_done(folder, i):
            res.append((i, "skipped", len(cache.read_keypoint_file(folder, i)[0]), 0.0, ""))
        else:
            todo.append((i, name))
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_decode, Path(image_dir) / todo[0][1]) if todo else None
        for k, (i, name) in enumerate(todo):
            rgb, err = fut.result()
            if k + 1 < len(todo):
                fut = ex.submit(_decode, Path(image_dir) / todo[k + 1][1])
            t0 = time.perf_counter()
            try:
                if err:
                    raise IOError(err)
                out = ext(rgb)
                cache.write_image(folder, i, out)
                res.append((i, "ok", len(out["kp"]), time.perf_counter() - t0, ""))
            except Exception as e:
                log.warning("image %s failed: %s", name, e)
                cache.write_failed(folder, i)
                res.append((i, "failed", 0, time.perf_counter() - t0, f"{type(e).__name__}: {e}"))
    return res


def _worker_main(wid: int, device, factory: str, kwargs: dict, task_q, result_q) -> None:
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)    # before anything torch-related is imported
    try:
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:
            pass
        ext = _import_factory(factory)(**kwargs)
        result_q.put(("ready", wid, ext.fingerprint_inputs()))
    except BaseException:
        result_q.put(("init_error", wid, traceback.format_exc()))
        return
    while True:
        msg = task_q.get()
        if msg is None:
            return
        task_id, folder, image_dir, items, key = msg
        run = getattr(ext, "run_chunk", None)       # matching engines bring their own chunk runner (M5)
        res = run(folder, image_dir, items, key) if run else _run_chunk(ext, folder, image_dir, items)
        result_q.put(("chunk_done", wid, task_id, res))


# ---------------------------------------------------------------- parent pool

@dataclass
class Chunk:
    dataset: str
    folder: str
    image_dir: str
    items: list                       # [(index, name)]
    attempt: int = 0
    task_id: int = 0
    key: str = ""                     # job-specific chunk identity (matching: shard name)


class ExtractJob:
    """Parent-side bookkeeping for extraction chunks. Items are (image_index, name); done = kp file in the cache."""

    def remaining(self, ch: Chunk) -> list:
        return [(i, n) for i, n in ch.items if not cache.is_done(ch.folder, i)]

    def record(self, results: dict, ch: Chunk, res) -> None:
        for i, st, n, sec, m in res:
            results[(ch.dataset, i)] = (st, n, sec, m)

    def recovered(self, results: dict, ch: Chunk, remaining: list) -> None:
        left = {i for i, _ in remaining}
        for i, _n in ch.items:
            if i not in left:
                results[(ch.dataset, i)] = ("ok", len(cache.read_keypoint_file(ch.folder, i)[0]), 0.0, "recovered")

    def single(self, ch: Chunk, item, task_id: int) -> Chunk:
        return Chunk(ch.dataset, ch.folder, ch.image_dir, [item], 1, task_id)

    def give_up(self, results: dict, ch: Chunk, remaining: list) -> None:
        for i, n in remaining:
            log.error("image %s marked failed after a second worker death", n)
            cache.write_failed(ch.folder, i)
            results[(ch.dataset, i)] = ("failed", 0, 0.0, "worker died twice")


@dataclass
class _Slot:
    wid: int
    device: object
    proc: object = None
    q: object = None
    ready: bool = False
    inflight: Chunk | None = None
    respawns: int = 0
    dead: bool = False


class WorkerPool:
    def __init__(self, factory: str, kwargs: dict | None = None, devices: list | None = None,
                 max_respawns: int = 4, start_timeout: float = 600.0):
        self.factory, self.kwargs = factory, dict(kwargs or {})
        self.devices = list(devices) if devices else default_devices()
        self.max_respawns, self.start_timeout = max_respawns, start_timeout
        self.ctx = mp.get_context("spawn")
        self.result_q = self.ctx.Queue()
        self.slots = [_Slot(w, d) for w, d in enumerate(self.devices)]
        self.inputs: dict | None = None
        self._ids = itertools.count(1)
        self._shutdown = threading.Event()
        self._extracting = False
        self.unfinished: list = []        # chunks not completed because of stop/shutdown_now (set by extract)

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown.is_set()

    def shutdown_now(self, grace_s: float = 5.0) -> None:
        """Hard stop; thread-safe, callable from a watchdog while extract() is blocked.

        Sets the stop flag (no more dispatch, no respawn, no requeue), waits up to grace_s for in-flight chunks to
        finish, then terminate()s and kill()s any worker still alive. Chunks that were still in flight are left out of
        the results and listed in `self.unfinished`; extract() then returns promptly with stopped=True.
        """
        self._shutdown.set()
        t_end = time.time() + max(0.0, grace_s)
        while self._extracting and any(s.inflight for s in self.slots) and time.time() < t_end:
            time.sleep(0.05)
        for s in self.slots:
            s.dead = True                       # never respawn
            p = s.proc
            if p is None or not p.is_alive():
                continue
            p.terminate()
        for s in self.slots:
            p = s.proc
            if p is None:
                continue
            p.join(timeout=2)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
            if s.q is not None:
                s.q.cancel_join_thread()

    def _spawn(self, s: _Slot) -> None:
        s.q, s.ready = self.ctx.Queue(), False
        s.proc = self.ctx.Process(target=_worker_main, daemon=True,
                                  args=(s.wid, s.device, self.factory, self.kwargs, s.q, self.result_q))
        s.proc.start()

    def start(self) -> dict:
        """Spawn all workers, wait until each built its extractor; returns the extractor fingerprint inputs."""
        for s in self.slots:
            self._spawn(s)
        t0 = time.time()
        while not all(s.ready for s in self.slots):
            self._poll(0.2)
            if time.time() - t0 > self.start_timeout:
                self.close()
                raise TimeoutError("workers did not become ready")
            for s in self.slots:
                if not s.ready and not s.proc.is_alive():
                    self.close()
                    raise RuntimeError(f"worker {s.wid} died during start-up (exit code {s.proc.exitcode})")
        return self.inputs

    def _poll(self, timeout: float):
        try:
            msg = self.result_q.get(timeout=timeout)
        except queue.Empty:
            return None
        kind, wid = msg[0], msg[1]
        if kind == "ready":
            if self.inputs is not None and msg[2] != self.inputs:
                raise RuntimeError(f"workers disagree on extractor inputs: {msg[2]} vs {self.inputs}")
            self.inputs = msg[2]
            self.slots[wid].ready = True
        elif kind == "init_error":
            self.close()
            raise RuntimeError(f"worker {wid} failed to initialise:\n{msg[2]}")
        return msg

    def extract(self, chunks: list[Chunk], stop_event=None, job=None) -> tuple[dict, bool]:
        """Run all chunks. Returns (results, stopped); extraction results are {(dataset, i): (status, n_kp, seconds, message)}.

        `job` supplies the parent-side bookkeeping (default ExtractJob); imc.matching.MatchJob does the same for pairs.
        """
        job = job or ExtractJob()
        pending = deque(chunks)
        results: dict = {}
        stopped = False

        def fail(ch: Chunk) -> None:
            remaining = job.remaining(ch)
            job.recovered(results, ch, remaining)
            if not remaining:
                return
            if ch.attempt == 0:
                log.warning("worker died on chunk of %d items; re-queueing %d one by one", len(ch.items), len(remaining))
                for it in reversed(remaining):
                    pending.appendleft(job.single(ch, it, next(self._ids)))
            else:
                job.give_up(results, ch, remaining)

        def on_msg(msg) -> None:
            if msg is not None and msg[0] == "chunk_done":
                s = self.slots[msg[1]]
                if s.inflight is not None and s.inflight.task_id == msg[2]:
                    job.record(results, s.inflight, msg[3])
                    s.inflight = None

        self.unfinished = []
        self._extracting = True
        try:
            stopped = self._extract_loop(pending, results, stop_event, job, fail, on_msg)
        finally:
            self._extracting = False
        return results, stopped

    def _extract_loop(self, pending, results, stop_event, job, fail, on_msg) -> bool:
        stopped = False
        sd = self._shutdown
        while pending or any(s.inflight for s in self.slots):
            if (sd.is_set() or (stop_event is not None and stop_event.is_set())) and not stopped:
                stopped = True
                if sd.is_set():
                    self.unfinished.extend(pending)
                pending.clear()
            for s in self.slots:
                if pending and s.ready and not s.dead and s.inflight is None and not sd.is_set():
                    ch = pending.popleft()
                    ch.task_id = ch.task_id or next(self._ids)
                    s.inflight = ch
                    s.q.put((ch.task_id, ch.folder, ch.image_dir, ch.items, ch.key))
            on_msg(self._poll(0.1))
            for s in self.slots:
                if sd.is_set():
                    if s.inflight is not None and not s.proc.is_alive():
                        self.unfinished.append(s.inflight)    # killed by shutdown_now: not done, no requeue
                        s.inflight = None
                    continue
                if s.dead or s.proc.is_alive():
                    continue
                while (m := self._poll(0.0)) is not None:     # results sent just before the death
                    on_msg(m)
                ch, s.inflight = s.inflight, None
                log.warning("worker %d died (exit code %s)", s.wid, s.proc.exitcode)
                if s.respawns < self.max_respawns:
                    s.respawns += 1
                    self._spawn(s)
                else:
                    s.dead = True
                if ch is not None:
                    fail(ch)
            if not sd.is_set() and all(s.dead for s in self.slots):
                while pending:
                    ch = pending.popleft()
                    ch.attempt = 1
                    fail(ch)
                break
        return stopped

    def close(self) -> None:
        for s in self.slots:
            if s.proc is not None and s.proc.is_alive():
                try:
                    s.q.put(None)
                except Exception:
                    pass
        for s in self.slots:
            if s.proc is not None:
                s.proc.join(timeout=5)
                if s.proc.is_alive():
                    s.proc.terminate()
                    s.proc.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
