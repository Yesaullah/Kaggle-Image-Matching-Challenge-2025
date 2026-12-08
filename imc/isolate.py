"""Run the pipeline as a child process under a hard timeout, and make sure a valid submission.csv exists afterwards.

The notebook cell calls `run_isolated(child_cmd(...), timeout_s, csv_path, sample_path)`. The runner's watchdog and its
last-resort os._exit live only inside the child, so the notebook kernel itself is never exited. Whatever the child does
(hang, crash, corrupt the CSV), the parent validates the file afterwards: valid -> keep; else restore `<csv>.bak`; else write
the all-outliers fallback. Never raises.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from .log import get_logger
from .safe_csv import SafeSubmission, write_atomic
from .submission import validate_submission

log = get_logger(__name__)
ROOT = Path(__file__).resolve().parent.parent


def child_cmd(config: str | Path, out_dir: str | Path, start_ts: float, handles_json: str | Path, sample: str | Path,
              rc_json: str | Path | None = None) -> list[str]:
    """Command line for `python -m imc.runner` (see imc.runner.child_main for the argument meaning)."""
    cmd = [sys.executable, "-m", "imc.runner", "--config", str(config), "--out", str(out_dir), "--start", repr(float(start_ts)),
           "--handles", str(handles_json), "--sample", str(sample)]
    if rc_json:
        cmd += ["--rc-json", str(rc_json)]
    return cmd


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill the child and everything it spawned."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=20)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.kill()
    except Exception:  # noqa: BLE001
        pass


def _kill_group(proc: subprocess.Popen) -> None:
    """POSIX: SIGKILL the child's whole process group (start_new_session made it the leader). Windows: no-op, because
    the parent pid is gone and its tree can no longer be addressed; the runner kills its own mapper children in finally."""
    if os.name != "nt":
        try:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass


def child_timeout(start_ts: float, cfg: dict, now: float | None = None, margin_s: float = 60.0) -> float:
    """Timeout for run_isolated: the child's own hard exit plus exit grace plus margin, counted from the true start.
    M8 note: pass log_path too, and call this right before run_isolated so the elapsed setup time is already deducted."""
    from .guard import Deadline
    from .runner import RunConfig
    dl = Deadline.from_cfg(cfg.get("guard"), start=start_ts)
    rc = RunConfig.from_cfg(cfg)
    return max(1.0, dl.hard_exit_at + rc.exit_grace_s + margin_s - (time.time() if now is None else now))


def _errors(csv_path: Path, sample: Path) -> list[str]:
    try:
        return validate_submission(csv_path, sample)
    except Exception as e:  # noqa: BLE001
        return [f"{type(e).__name__}: {e}"]


def ensure_valid_csv(csv_path: str | Path, sample_path: str | Path) -> str:
    """'valid' | 'restored_bak' | 'fallback' | 'failed'. Repairs `csv_path` in place. Never raises."""
    csv_path, sample = Path(csv_path), Path(sample_path)
    try:
        if csv_path.exists() and not _errors(csv_path, sample):
            return "valid"
        bak = csv_path.with_name(csv_path.name + ".bak")
        if bak.exists() and not _errors(bak, sample):
            write_atomic(SafeSubmission._read(bak), csv_path)
            if not _errors(csv_path, sample):
                return "restored_bak"
        SafeSubmission(sample, csv_path)                       # writes the all-outliers fallback atomically
        return "fallback" if not _errors(csv_path, sample) else "failed"
    except Exception as e:  # noqa: BLE001
        log.error("ensure_valid_csv failed: %s: %s", type(e).__name__, e)
        return "failed"


def run_isolated(cmd: list[str], timeout_s: float, csv_path: str | Path, sample_path: str | Path,
                 cwd: str | Path | None = None, log_path: str | Path | None = None) -> dict:
    """Run `cmd` with a hard timeout, then repair the CSV if needed. Returns a status dict, never raises.

    status: 'ok' (exit 0) | 'child_error' (non-zero exit) | 'timeout' (tree killed) | 'spawn_failed'.
    """
    csv_path, sample = Path(csv_path), Path(sample_path)
    t0 = time.time()
    info: dict = {"status": "spawn_failed", "returncode": None, "csv": None, "wall_s": 0.0}
    try:
        info["csv_before"] = ensure_valid_csv(csv_path, sample)            # a valid file exists before the child starts
        kw: dict = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        out = open(log_path, "ab") if log_path else subprocess.DEVNULL
        try:
            proc = subprocess.Popen(cmd, cwd=str(cwd or ROOT), stdout=out, stderr=subprocess.STDOUT, **kw)
            try:
                proc.wait(timeout=max(0.1, timeout_s))
                info["status"] = "ok" if proc.returncode == 0 else "child_error"
                _kill_group(proc)                     # no grandchild may outlive a normally exiting child
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    pass
                info["status"] = "timeout"
            info["returncode"] = proc.returncode
        finally:
            if log_path:
                out.close()
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"
        log.error("run_isolated: %s", info["error"])
    info["csv"] = ensure_valid_csv(csv_path, sample)
    info["wall_s"] = round(time.time() - t0, 2)
    return info
