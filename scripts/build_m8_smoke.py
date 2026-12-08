"""Generate notebooks/m8_smoke.py: a single-file Kaggle CPU script that smoke-tests the M8 process-tree guarantees on Linux.

Build:       python scripts/build_m8_smoke.py
Local run:   SMOKE_WORK=build/m8/smoke .venv/Scripts/python notebooks/m8_smoke.py      (POSIX-only checks are skipped)
Push:        NEEDS USER APPROVAL (runs on Kaggle; the kernel slug becomes k230076murtazajafri/imc-m8-smoke; no --competition):
             python scripts/kaggle_ops.py push m8_smoke --yes --no-gpu --kernel-source k230076murtazajafri/imc-m3-builder --timeout 1800

Cases (results in WORK/smoke_results.json, all_ok at the end, the script always exits 0):
  E pycolmap  offline install from the builder wheels (flexglue.pth dir's parent has wheels/pycolmap-*.whl), version recorded
  A ok        runner child via run_isolated with stub hooks: status ok, CSV valid, rows replaced, run_report.json
  B hang_tree hung SIGTERM-ignoring pool workers + grandchildren + mapper child: parent timeout SIGKILLs the group, no PID survives
  C self_exit same tree under a scaled guard: the runner watchdog finalizes and hard-exits before the parent timeout
  D stub_pipeline imc.prepare (stub extractor) -> runner child (stub matcher, real pool, real mapper if pycolmap) (needs imc/prepare.py)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_FILES = ["tests/runner_hooks.py", "tests/worker_stubs.py", "tests/smoke_hooks.py"]

BODY = r'''
import csv, json, os, platform, shutil, subprocess, sys, tempfile, threading, time, traceback
from pathlib import Path

IS_POSIX = os.name != "nt"
WORK = Path(os.environ.get("SMOKE_WORK") or "/kaggle/working").resolve()
WORK.mkdir(parents=True, exist_ok=True)
PKG = Path(tempfile.mkdtemp(prefix="m8pkg_")).resolve()
for rel, text in SOURCES.items():
    p = PKG / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
(PKG / "tests" / "__init__.py").write_text("")
os.environ["PYTHONPATH"] = os.pathsep.join([str(PKG)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
sys.path.insert(0, str(PKG))
os.chdir(PKG)

R = {"python": sys.version, "platform": platform.platform(), "cpus": os.cpu_count(), "posix": IS_POSIX, "cases": {}}
RES = WORK / "smoke_results.json"
HOOK_ENV = ("IMC_RUNNER_HOOKS", "SMOKE_PID_DIR", "IMC_GUARD_SCALE", "IMC_GUARD_CHEAP_END_S", "IMC_GUARD_MAP_END_S",
            "IMC_GUARD_FINAL_WRITE_S", "IMC_GUARD_HARD_EXIT_S")


def log(m):
    print(f"[m8 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def save():
    RES.write_text(json.dumps(R, indent=1, default=str))


class env:
    """Set env vars for a case and restore them afterwards (children inherit os.environ)."""
    def __init__(self, **kv):
        self.kv = {k: str(v) for k, v in kv.items()}

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in HOOK_ENV}
        for k in HOOK_ENV:
            os.environ.pop(k, None)
        os.environ.update(self.kv)

    def __exit__(self, *a):
        for k in HOOK_ENV:
            os.environ.pop(k, None)
            if self.old[k] is not None:
                os.environ[k] = self.old[k]


def case(name):
    def deco(fn):
        t = time.time()
        try:
            out = fn() or {}
            ent = {"ok": True, **out}
        except Exception as e:  # noqa: BLE001
            ent = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1800:]}
        ent["seconds"] = round(time.time() - t, 2)
        if ent.get("skipped"):
            ent["ok"] = None
        R["cases"][name] = ent
        log(f"{name}: {json.dumps(ent, default=str)[:400]}")
        save()
        return fn
    return deco


# ------------------------------------------------------------------------ helpers
from imc.isolate import child_cmd, run_isolated  # noqa: E402
from imc.safe_csv import SafeSubmission  # noqa: E402
from imc.submission import image_id, validate_submission  # noqa: E402

HDR = ["image_id", "dataset", "scene", "image", "rotation_matrix", "translation_vector"]
NAN9, NAN3 = ";".join(["nan"] * 9), ";".join(["nan"] * 3)


def make_case_dir(name):
    d = WORK / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d


def write_sample(path, spec):
    """spec = {dataset: [image names]}"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        for ds, names in spec.items():
            for n in names:
                w.writerow([image_id(ds, n), ds, "outliers", n, NAN9, NAN3])


def fake_handles(d, spec):
    """cache-like folders holding only manifest.json (what the stub hooks need); returns handles.json path."""
    out = {}
    for ds, names in spec.items():
        f = d / "cache" / ds
        f.mkdir(parents=True)
        (f / "manifest.json").write_text(json.dumps({"images": names}))
        out[ds] = str(f)
    p = d / "handles.json"
    p.write_text(json.dumps(out))
    return p


SPEC = {"dsA": [f"a{i:02d}.png" for i in range(6)], "dsB": [f"b{i:02d}.png" for i in range(8)]}


def rc_json(d, **kw):
    base = {"grace_s": 0.5, "exit_grace_s": 1.0, "map_floor_s": 5, "map_min_s": 0.1, "per_image_s": 0.0, "poll_s": 0.05,
            "map_wait_grace_s": 3, "kill_grace_s": 1.0}
    base.update(kw)
    p = d / "rc.json"
    p.write_text(json.dumps(base))
    return p


def guard(cheap, map_end, final, hard):
    return {"IMC_GUARD_CHEAP_END_S": cheap, "IMC_GUARD_MAP_END_S": map_end, "IMC_GUARD_FINAL_WRITE_S": final,
            "IMC_GUARD_HARD_EXIT_S": hard}


def pid_state(pid):
    """None = gone, 'Z' = zombie (dead, not yet reaped), else the /proc state letter (or 'alive')."""
    if IS_POSIX and Path("/proc").is_dir():
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            return None
    if IS_POSIX:
        try:
            os.kill(pid, 0)
            return "alive"
        except OSError:
            return None
    return "alive" if pid in win_pids() else None


def win_pids():
    try:
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=20).stdout
        return {int(r[1]) for r in csv.reader(out.splitlines()) if len(r) > 1 and r[1].isdigit()}
    except Exception:  # noqa: BLE001
        return set()


def alive(pid):
    return pid_state(pid) not in (None, "Z")


def read_pids(pid_dir):
    return {p.stem: int(p.read_text()) for p in sorted(Path(pid_dir).glob("*.pid"))} if Path(pid_dir).is_dir() else {}


def pgrep_count(pattern):
    if not IS_POSIX:
        return None
    r = subprocess.run(["pgrep", "-fc", pattern], capture_output=True, text=True)
    return int((r.stdout or "0").strip() or 0)


def csv_ok(csvp, sample):
    errs = validate_submission(csvp, sample)
    assert errs == [], errs[:3]


def run_child(d, sample, hooks, guard_env, rc, timeout, handles=None, pid_dir=None, rc_over=None):
    """One runner child through run_isolated under the given env; returns (info, wall, out_dir)."""
    out = d / "out"
    handles = handles or fake_handles(d, SPEC)
    kv = {**guard_env}
    if hooks:
        kv["IMC_RUNNER_HOOKS"] = hooks
    if pid_dir:
        kv["SMOKE_PID_DIR"] = str(pid_dir)
    cmd = child_cmd("configs/default.yaml", out, time.time(), handles, sample, rc)
    with env(**kv):
        t0 = time.time()
        info = run_isolated(cmd, timeout, out / "submission.csv", sample, log_path=d / "child.log")
    info["wall_measured_s"] = round(time.time() - t0, 2)
    return info, out


def child_log(d):
    try:
        return (d / "child.log").read_text(errors="replace")[-1500:]
    except OSError:
        return ""


# ------------------------------------------------------------------------ E: pycolmap
PYCOLMAP = {}


@case("E_pycolmap")
def _():
    import importlib.util
    out = {}
    if importlib.util.find_spec("pycolmap") is None:
        flex = sorted(Path("/kaggle/input").rglob("flexglue.pth")) if Path("/kaggle/input").is_dir() else []
        wheels = sorted((flex[0].parent.parent / "wheels").glob("pycolmap-*.whl")) if flex else []
        if not wheels:
            PYCOLMAP["version"] = None
            return {"skipped": "pycolmap missing and no builder wheels found (D falls back to a hook map_fn)"}
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links",
                            str(wheels[0].parent), str(wheels[0])], capture_output=True, text=True)
        assert r.returncode == 0, (r.stdout + r.stderr)[-500:]
        out["installed_from"] = str(wheels[0])
    r = subprocess.run([sys.executable, "-c", "import pycolmap; print(pycolmap.__version__)"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    PYCOLMAP["version"] = r.stdout.strip()
    return {**out, "version": PYCOLMAP["version"]}


# ------------------------------------------------------------------------ A: ok
@case("A_ok")
def _():
    d = make_case_dir("A_ok")
    sample = d / "sample.csv"
    write_sample(sample, SPEC)
    info, out = run_child(d, sample, "tests.runner_hooks:ok", guard(20, 30, 40, 50), rc_json(d), 120)
    assert info["status"] == "ok" and info["returncode"] == 0, (info, child_log(d))
    assert info["csv"] == "valid"
    csv_ok(out / "submission.csv", sample)
    rows = SafeSubmission._read(out / "submission.csv")
    replaced = sum(1 for r in rows if r["scene"] != "outliers")
    assert replaced == sum(len(v) for v in SPEC.values()), replaced
    rep = json.loads((out / "run_report.json").read_text())
    assert rep["ok"] and all(f["status"] == "ok" for f in rep["folders"].values()) and set(rep["folders"]) == set(SPEC)
    return {"wall_s": info["wall_s"], "rows_replaced": replaced}


# ------------------------------------------------------------------------ B: hang_tree (the key check)
@case("B_hang_tree")
def _():
    d = make_case_dir("B_hang_tree")
    sample = d / "sample.csv"
    write_sample(sample, SPEC)
    pid_dir = d / "pids"
    TIMEOUT = 30.0
    # guard far beyond the timeout, so the child's own watchdog cannot clean up: only the parent's kill can
    rc = rc_json(d, map_floor_s=1000, map_wait_grace_s=100, kill_grace_s=1.0, exit_grace_s=100)
    snaps, stop = [], threading.Event()

    def monitor():
        while not stop.is_set():
            pids = read_pids(pid_dir)
            if IS_POSIX:
                st = {r: (p, pid_state(p)) for r, p in pids.items()}
            else:
                live = win_pids()
                st = {r: (p, "alive" if p in live else None) for r, p in pids.items()}
            snaps.append((time.time(), st))
            stop.wait(0.5)

    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    t0 = time.time()
    info, out = run_child(d, sample, "tests.smoke_hooks:hang_tree", guard(1000, 1100, 1200, 1300), rc, TIMEOUT, pid_dir=pid_dir)
    stop.set()
    th.join(5)
    wall = time.time() - t0
    assert info["status"] == "timeout", (info, child_log(d))
    assert wall < TIMEOUT + 15, wall
    assert info["csv"] in ("valid", "restored_bak", "fallback"), info
    csv_ok(out / "submission.csv", sample)
    pids = read_pids(pid_dir)
    roles = sorted(pids)
    assert any(r.startswith("worker_gc") for r in roles) or any(r.startswith("worker") for r in roles), roles
    assert any(r.startswith("mapper") for r in roles), f"no mapper child recorded: {roles}"
    assert len(pids) >= 4, f"expected >= 4 descendants recorded, got {roles}"
    # every recorded PID must have been alive shortly before the kill (else the test proves nothing)
    pre = [s for t, s in snaps if t < t0 + TIMEOUT - 1]
    assert pre, "no monitor snapshot before the kill"
    last = pre[-1]
    not_alive_before = [r for r in pids if last.get(r, (0, None))[1] in (None, "Z")]
    assert not not_alive_before, f"descendants already dead before the timeout: {not_alive_before}"
    time.sleep(1.0)
    states = {r: pid_state(p) for r, p in pids.items()}
    survivors = {r: s for r, s in states.items() if s not in (None, "Z")}
    zombies = [r for r, s in states.items() if s == "Z"]
    assert not survivors, f"processes survived the kill: {survivors}"
    left_runner = pgrep_count("imc.runner")
    left_bridge = pgrep_count("imc.colmap_bridge")
    assert not left_runner, f"{left_runner} imc.runner process(es) alive"
    return {"posix_only_checks": "ran" if IS_POSIX else "skipped_pgrep_proc", "status": info["status"], "wall_s": round(wall, 2),
            "csv": info["csv"], "descendants": roles, "zombies_unreaped": zombies, "pgrep_imc_runner": left_runner,
            "pgrep_imc_colmap_bridge": left_bridge}


# ------------------------------------------------------------------------ C: self_exit
@case("C_self_exit")
def _():
    d = make_case_dir("C_self_exit")
    sample = d / "sample.csv"
    write_sample(sample, SPEC)
    pid_dir = d / "pids"
    TIMEOUT = 60.0
    rc = rc_json(d, map_floor_s=1000, map_wait_grace_s=2, kill_grace_s=1.0, exit_grace_s=1.0, child_grace_s=1.0)
    info, out = run_child(d, sample, "tests.smoke_hooks:self_exit", guard(5, 8, 10, 11), rc, TIMEOUT, pid_dir=pid_dir)
    assert info["status"] == "ok", (info, child_log(d))
    assert info["wall_s"] < 11 + 1 + 15, info["wall_s"]                   # hard_exit + exit_grace + startup slack
    csv_ok(out / "submission.csv", sample)
    rep = json.loads((out / "run_report.json").read_text())
    ev = [e["event"] for e in rep["events"]]
    assert "hard_exit" in ev and rep.get("hard_exit") is True and "finalize" in ev and "hard_stop" in ev, ev
    time.sleep(1.0)
    pids = read_pids(pid_dir)
    assert any(r.startswith("mapper_gc") for r in pids), sorted(pids)
    if IS_POSIX:                                                         # fork is fast; spawn on Windows may not be up in time
        assert any(r.startswith("worker_gc") for r in pids), f"pool workers never started: {sorted(pids)}"
    survivors = {r: pid_state(p) for r, p in pids.items() if alive(p)}
    if IS_POSIX:                                       # Windows has no group kill after the parent is gone: orphans are expected
        assert not survivors, f"processes survived the child's exit: {survivors}"
    for p in [p for r, p in pids.items() if alive(p)]:      # tidy up so a Windows run leaves nothing behind
        subprocess.run(["taskkill", "/F", "/PID", str(p)], capture_output=True) if not IS_POSIX else None
    return {"windows_orphans_posix_only": None if IS_POSIX else sorted(survivors), "wall_s": info["wall_s"], "events": sorted(set(ev)), "descendants": sorted(pids),
            "pgrep_imc_runner": pgrep_count("imc.runner")}


# ------------------------------------------------------------------------ D: stub pipeline (prepare -> runner)
@case("D_stub_pipeline")
def _():
    if "imc/prepare.py" not in SOURCES:
        return {"skipped": "imc/prepare.py was not present when this script was built"}
    sys.path.insert(0, str(PKG))
    from tests.worker_stubs import make_images
    d = make_case_dir("D_stub_pipeline")
    spec = {}
    for k, (ds, n) in enumerate([("dsA", 8), ("dsB", 10)]):
        names = make_images(d / "images" / ds, n, seed=k)
        spec[ds] = {"image_dir": str(d / "images" / ds), "images": names}
    sample = d / "sample.csv"
    write_sample(sample, {ds: v["images"] for ds, v in spec.items()})
    (d / "specs.json").write_text(json.dumps(spec))
    (d / "ext.json").write_text(json.dumps({"n_kp": 80, "glob_dim": 16, "desc_shape": None}))
    handles = d / "handles.json"
    start = time.time()
    cmd = [sys.executable, "-m", "imc.prepare", "--config", "configs/default.yaml", "--start", repr(start), "--specs", str(d / "specs.json"),
           "--out", str(handles), "--cache-root", str(d / "cache"), "--ext-json", str(d / "ext.json"),
           "--factory", "imc.workers:StubExtractor", "--devices", "[null, null]", "--report", str(d / "prepare_report.json")]
    with env(**guard(150, 200, 250, 280)):
        t0 = time.time()
        with open(d / "prepare.log", "ab") as lf:
            pr = subprocess.run(cmd, cwd=str(PKG), stdout=lf, stderr=subprocess.STDOUT, timeout=240)
    prep_s = round(time.time() - t0, 2)
    plog = (d / "prepare.log").read_text(errors="replace")[-1500:]
    assert pr.returncode == 0 and handles.exists(), (pr.returncode, plog)
    hmap = json.loads(handles.read_text())
    assert hmap, plog
    use_colmap = bool(PYCOLMAP.get("version"))
    rcp = rc_json(d, backend="stub", backend_kwargs={}, devices=[None, None], map_floor_s=30, map_wait_grace_s=10,
                  grace_s=5, exit_grace_s=3, kill_grace_s=2)
    info, out = run_child(d, sample, None if use_colmap else "tests.smoke_hooks:stub_map_only", guard(60, 100, 130, 150),
                          rcp, 220, handles=handles)
    assert info["status"] == "ok", (info, child_log(d))
    csv_ok(out / "submission.csv", sample)
    rep = json.loads((out / "run_report.json").read_text())
    assert set(rep["folders"]) == set(hmap) and all("status" in f for f in rep["folders"].values()), rep["folders"]
    time.sleep(1.0)
    left = {p: pgrep_count(p) for p in ("imc.runner", "imc.colmap_bridge", "multiprocessing")}
    assert not any(v for v in left.values() if v), left
    return {"prepare_s": prep_s, "run_s": info["wall_s"], "map": "pycolmap " + PYCOLMAP["version"] if use_colmap else "hook map_fn (no pycolmap)",
            "folder_status": {k: v.get("status") for k, v in rep["folders"].items()},
            "registered": {k: v.get("registered") for k, v in rep["folders"].items()}, "pgrep_left": left}


R["all_ok"] = all(c["ok"] is not False for c in R["cases"].values())
save()
log(f"ALL OK: {R['all_ok']}  (skipped: {[k for k, c in R['cases'].items() if c['ok'] is None]})")
'''


def build() -> Path:
    src = {}
    for p in sorted((ROOT / "imc").glob("*.py")):
        src[f"imc/{p.name}"] = p.read_text(encoding="utf-8")
    for rel in TEST_FILES:
        src[rel] = (ROOT / rel).read_text(encoding="utf-8")
    src["configs/default.yaml"] = (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    head = ('"""GENERATED by scripts/build_m8_smoke.py -- do not edit; edit the sources and regenerate.\n\n'
            + (__doc__ or "").split("Build:", 1)[1].join(["Build:", ""]) + '"""\n')
    out = ROOT / "notebooks" / "m8_smoke.py"
    out.write_text(head + f"SOURCES = {src!r}\n" + BODY, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
