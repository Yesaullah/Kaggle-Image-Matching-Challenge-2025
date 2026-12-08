"""Generate notebooks/m6_linux_check.py: a single-file Kaggle script that embeds the M6 bridge sources.

python scripts/build_m6_linux_check.py
Push (needs approval): scripts/kaggle_ops.py push m6_linux_check --yes --kernel-source <owner>/imc-m3-builder --timeout 1800
T4 GPU is not needed (pycolmap CPU): use --no-gpu to spare the GPU quota.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EMBED = {
    "imc/__init__.py": "imc/__init__.py",
    "imc/log.py": "imc/log.py",
    "imc/matchset.py": "imc/matchset.py",
    "imc/colmap_bridge.py": "imc/colmap_bridge.py",
    "synth.py": "tests/synth.py",
    "probe_pycolmap.py": "scripts/probe_pycolmap.py",
}

BODY = r'''
import json, os, platform, subprocess, sys, tempfile, time, traceback
from pathlib import Path

WORK = Path(os.environ.get("M6_WORK") or "/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
PKG = Path(tempfile.mkdtemp(prefix="m6pkg_"))
for rel, text in SOURCES.items():
    p = PKG / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
sys.path.insert(0, str(PKG))
report = {"python": sys.version, "platform": platform.platform(), "cpus": os.cpu_count(), "steps": {}}


def log(m):
    print(f"[m6 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def step(name):
    def deco(fn):
        t = time.time()
        try:
            out = fn()
            report["steps"][name] = {"ok": True, "seconds": round(time.time() - t, 2), **(out or {})}
        except Exception as e:  # noqa: BLE001
            report["steps"][name] = {"ok": False, "seconds": round(time.time() - t, 2), "error": f"{type(e).__name__}: {e}",
                                     "traceback": traceback.format_exc()[-1500:]}
        log(f"{name}: {json.dumps(report['steps'][name])[:300]}")
        (WORK / "m6_linux_results.json").write_text(json.dumps(report, indent=1))
        return fn
    return deco


@step("install_pycolmap_offline")
def _():
    import importlib.util
    if importlib.util.find_spec("pycolmap"):
        return {"already_installed": True}
    wheels = [p for p in Path("/kaggle/input").rglob("wheels") if p.is_dir()]
    assert wheels, "no wheels folder under /kaggle/input (attach the imc-m3-builder notebook output)"
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", str(wheels[0]),
                        "pycolmap"], capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-500:]
    return {"wheels": str(wheels[0])}


@step("probe_pycolmap")
def _():
    r = subprocess.run([sys.executable, str(PKG / "probe_pycolmap.py")], capture_output=True, text=True)
    (WORK / "probe_pycolmap.log").write_text(r.stdout + r.stderr)
    fails = [l for l in r.stdout.splitlines() if l.startswith("FAIL")]
    assert r.returncode == 0 and not fails, f"exit {r.returncode}; {fails[:6]}"
    return {"tail": r.stdout.strip().splitlines()[-1]}


# --- synthetic folder through the real bridge, in-process and in a spawned child ---
from imc import colmap_bridge as cb  # noqa: E402
import synth  # noqa: E402

folder = {}


@step("make_synthetic_folder")
def _():
    folder["fm"], folder["gt"] = synth.make_folder(WORK / "synth")
    return {"images": len(folder["fm"].images), "pairs": len(folder["fm"].pairs)}


def big_models(res):
    return sorted(len(m) for m in res.models if len(m) >= 7)


@step("in_process_run")
def _():
    res = cb.run_folder(folder["fm"], {"verify": {"max_error": 4.0}}, WORK / "w_inproc")
    assert res.status == "ok" and big_models(res) == [8, 8], (res.status, res.message, [len(m) for m in res.models])
    return {"status": res.status, "stats": res.stats}


@step("subprocess_roundtrip_linux")
def _():
    res = cb.run_in_subprocess(folder["fm"], {"verify": {"max_error": 4.0}}, WORK / "w_sub", deadline_s=300)
    assert res.status == "ok" and big_models(res) == [8, 8], (res.status, res.message)
    return {"status": res.status, "stats": res.stats}


@step("subprocess_hard_kill_linux")
def _():
    t = time.time()
    res = cb.run_in_subprocess(folder["fm"], None, WORK / "w_kill", deadline_s=0.3)
    wall = time.time() - t
    assert res.status == "killed" and res.models == [] and wall < 30, (res.status, wall)
    return {"status": res.status, "wall_s": round(wall, 2)}


@step("zombie_check_after_kill")
def _():
    r = subprocess.run(["pgrep", "-fc", "imc.colmap_bridge"], capture_output=True, text=True)
    left = int((r.stdout or "0").strip() or 0)
    assert left == 0, f"{left} bridge child process(es) still alive after the kill"
    return {"bridge_children_alive": left}


@step("cancel_recovers_models_on_disk")
def _():
    import pycolmap
    cfg = cb.default_cfg({"verify": {"max_error": 4.0}})
    db = WORK / "w_cancel" / "c.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    cb.build_database(folder["fm"], db, cfg)
    cb.verify(db, cfg)
    cb.map_models(db, folder["fm"].image_dir, WORK / "w_cancel" / "sparse", cfg)
    rescued = cb.read_models_from_dir(WORK / "w_cancel" / "sparse")
    assert sorted(len(m) for m in rescued if len(m) >= 7) == [8, 8], [len(m) for m in rescued]
    tok = pycolmap.CancellationToken()
    tok.cancel()
    try:
        cb.map_models(db, folder["fm"].image_dir, WORK / "w_cancel" / "sp2", cfg, token=tok)
        raised = False
    except Exception as e:  # noqa: BLE001
        raised = type(e).__name__
    return {"cancelled_token_raises": raised, "recovered_models": [len(m) for m in rescued]}


report["all_ok"] = all(s["ok"] for s in report["steps"].values())
(WORK / "m6_linux_results.json").write_text(json.dumps(report, indent=1))
log(f"ALL OK: {report['all_ok']}")
'''


def build() -> Path:
    src = {k: (ROOT / v).read_text(encoding="utf-8") for k, v in EMBED.items()}
    text = ("# GENERATED by scripts/build_m6_linux_check.py -- do not edit; edit the sources and regenerate.\n"
            "# Kaggle check of the M6 bridge on Linux: offline pycolmap install, API probe, spawned subprocess, hard kill.\n"
            f"SOURCES = {src!r}\n" + BODY)
    out = ROOT / "notebooks" / "m6_linux_check.py"
    out.write_text(text, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
