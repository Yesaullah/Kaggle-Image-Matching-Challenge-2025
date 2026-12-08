"""Generate notebooks/m6_cpu.py: a CPU-only Kaggle script that runs the M6 COLMAP stage on the saved M5 outputs.

No GPU quota is used: it reads the match stores of kernel `imc-m5-match` (kernel source) and the competition train images,
installs pycolmap offline from the builder wheels, and maps every training folder for several "arms" (covisibility cutoff,
per-folder cap), recording per-folder wall/verify/map seconds. Score the CSVs offline afterwards (scripts/m6_cpu_post.py).

python scripts/build_m6_cpu.py
Push (NEEDS USER APPROVAL; any account, CPU session, offline):
  python scripts/kaggle_ops.py push m6_cpu --yes --no-gpu --competition \
      --kernel-source k230076murtazajafri/imc-m3-builder --kernel-source k230076murtazajafri/imc-m5-match --timeout 18000
Env knobs (Kaggle: set in the script header ARMS): M6_ARMS="name:min_covis:cap_s,..." M6_TOTAL_S (default 15000), M6_THREADS (default 4).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import build_m5_match as m5  # noqa: E402

EMBED = m5.EMBED

BODY = r'''
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

INPUT = Path(os.environ.get("M6_INPUT", "/kaggle/input")).resolve()
WORK = Path(os.environ.get("M6_WORK", "/kaggle/working")).resolve()
TOTAL_S = float(os.environ.get("M6_TOTAL_S", 15000))
THREADS = int(os.environ.get("M6_THREADS", 4))
# name:min_covisibility:per_folder_cap_s ; arms run one after the other over all folders (smallest first)
ARMS = [a.split(":") for a in os.environ.get("M6_ARMS", "base:0.5:1500,cov07:0.7:1500").split(",")]
START = time.time()


class Handle:
    def __init__(self, folder):
        self.folder = folder

    def manifest(self):
        return json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))


def save_json(obj, path):
    tmp = str(path) + ".tmp"
    Path(tmp).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    pkg = Path(tempfile.mkdtemp(prefix="m6pkg_"))
    for rel, text in SOURCES.items():
        p = pkg / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    sys.path.insert(0, str(pkg))
    os.environ["PYTHONPATH"] = str(pkg) + os.pathsep + os.environ.get("PYTHONPATH", "")
    report = {"cpus": os.cpu_count(), "arms": ARMS, "steps": {}, "folders": {}}
    out = WORK / "m6_out"
    out.mkdir(exist_ok=True)
    try:
        # ---- mounts
        manifests = sorted(INPUT.rglob("manifest_*.json"))
        assert manifests, f"no manifest_*.json (M5 output) under {INPUT}"
        src = manifests[0].parent
        labels = sorted(INPUT.rglob("train_labels.csv"))
        assert labels, "no train_labels.csv"
        train = labels[0].parent / "train"
        report["mounts"] = {"m5_out": str(src), "train": str(train)}
        # ---- pycolmap (offline wheel from the builder dataset)
        try:
            import pycolmap  # noqa: F401
        except Exception:
            flex = sorted(INPUT.rglob("flexglue.pth"))
            assert flex, "pycolmap missing and no builder dataset mounted"
            wheels = sorted((flex[0].parent.parent / "wheels").glob("pycolmap-*.whl"))
            assert wheels, "no pycolmap wheel in the builder dataset"
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", str(wheels[0].parent), str(wheels[0])],
                               capture_output=True, text=True)
            assert r.returncode == 0, (r.stdout + r.stderr)[-800:]
            importlib.invalidate_caches()
        import pycolmap
        report["pycolmap"] = pycolmap.__version__
        # ---- unpack the minimal cache tree the stage needs
        cache_root = WORK / "m6cache"
        handles = {}
        for mf in manifests:
            d = mf.stem[len("manifest_"):]
            f = cache_root / d
            (f / "kp").mkdir(parents=True, exist_ok=True)
            m = json.loads(mf.read_text(encoding="utf-8"))
            m["image_dir"] = str(train / d)
            (f / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            shutil.copyfile(src / f"matches_{d}.npz", f / "matches_main.npz")
            shutil.copyfile(src / f"pairs_{d}.npz", f / "pairs.npz")
            with np.load(src / f"kp_{d}.npz") as z:
                for i in range(len(m["images"])):
                    kp = z[f"kp{i}"].astype(np.float32)
                    np.savez(f / "kp" / f"{i:05d}.npz", kp=kp, scores=np.zeros(len(kp), np.float32))
            handles[d] = Handle(f)
        report["steps"]["unpack"] = {"folders": len(handles), "seconds": round(time.time() - START, 1)}
        save_json(report, WORK / "m6_results.json")
        # ---- arms
        from imc import m6_stage
        from imc.config import load_config
        cfg = json.loads(CFG_JSON)
        colmap_cfg = dict(cfg["colmap"], num_threads=THREADS)
        for name, covis, cap in ARMS:
            adir = out / name
            adir.mkdir(exist_ok=True)
            remaining = TOTAL_S - (time.time() - START)
            if remaining < 120:
                report["steps"][name] = {"skipped": "global time cap"}
                continue
            t0 = time.time()
            try:
                res = m6_stage.run_stage(handles, colmap_cfg, adir, float(covis), START + TOTAL_S, float(cap))
                report["folders"][name] = res["folders"]
                report["steps"][name] = {"ok": True, "seconds": round(time.time() - t0, 1), "csv": res["csv"]}
            except Exception as e:  # noqa: BLE001
                report["steps"][name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:]}
            save_json(report, WORK / "m6_results.json")
            for w in adir.glob("work_*"):           # keep the output small: only the CSV and the report stay
                shutil.rmtree(w, ignore_errors=True)
    except Exception as e:  # noqa: BLE001
        report["fatal"] = f"{type(e).__name__}: {e}"
        report["traceback"] = traceback.format_exc()[-2000:]
    report["wall_s"] = round(time.time() - START, 1)
    save_json(report, WORK / "m6_results.json")
    print(f"[m6cpu {report['wall_s']}s] done; fatal={report.get('fatal')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build() -> Path:
    from imc.config import load_config
    import json

    cfg = load_config("configs/default.yaml")
    src = {k: (ROOT / v).read_text(encoding="utf-8") for k, v in EMBED.items()}
    src["imc/config.py"] = (ROOT / "imc/config.py").read_text(encoding="utf-8")
    cfg_json = json.dumps({"colmap": cfg["colmap"]})
    head = "# GENERATED by scripts/build_m6_cpu.py -- do not edit; regenerate." + chr(10)
    text = head + f"SOURCES = {src!r}\nCFG_JSON = {cfg_json!r}\n" + BODY
    out = ROOT / "notebooks" / "m6_cpu.py"
    out.write_text(text, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
