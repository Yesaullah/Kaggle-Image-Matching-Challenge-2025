# Kaggle environment check. Needs no competition data. Prints everything and writes env_check.json
# (to /kaggle/working if it exists, else the current directory).
# Push it with GPU T4 x2; run once with internet ON and once OFF to compare the pip result.
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile

report = {}


def sh(cmd, timeout=120):
    """Return (exit code, combined output); never raises."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


report["python"] = sys.version
report["platform"] = platform.platform()
report["libc"] = " ".join(platform.libc_ver())
report["cpu_count"] = os.cpu_count()
if hasattr(os, "sched_getaffinity"):
    report["cpu_affinity_count"] = len(os.sched_getaffinity(0))

# --- GPU, torch, CUDA ---
code, out = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"])
report["nvidia_smi"] = out if code == 0 else f"failed: {out[-300:]}"
try:
    import torch

    report["torch"] = torch.__version__
    report["torch_cuda_build"] = torch.version.cuda
    report["cuda_available"] = torch.cuda.is_available()
    report["gpu_count"] = torch.cuda.device_count()
    report["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    report["gpu_capability"] = [list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]
    report["cudnn"] = torch.backends.cudnn.version()
except Exception as e:  # noqa: BLE001
    report["torch_error"] = f"{type(e).__name__}: {e}"

# --- libraries: each imported in its own process, so a hard crash cannot lose the report ---
for mod in ["torchvision", "pycolmap", "hloc", "lightglue", "flexglue", "dad", "kornia", "kornia_rs", "einops", "PIL",
            "matplotlib", "packaging", "timm", "transformers", "cv2", "h5py", "numpy", "scipy", "pandas"]:
    code, out = sh([sys.executable, "-c", f"import {mod} as m; print(getattr(m, '__version__', ''))"])
    last = out.splitlines()[-1] if out else ""
    report[f"import_{mod}"] = f"ok {last}".strip() if code == 0 else f"failed (exit {code}): {last[-300:]}"
report["colmap_binary"] = shutil.which("colmap") or "not on PATH"

# --- installed distribution versions (None = not installed) ---
from importlib import metadata  # noqa: E402

for dist in ["torch", "torchvision", "numpy", "opencv-python", "opencv-python-headless", "pillow", "kornia",
             "kornia-rs", "einops", "packaging", "matplotlib", "pycolmap", "lightglue", "flexglue", "dad-detector"]:
    try:
        report[f"dist_{dist}"] = metadata.version(dist)
    except metadata.PackageNotFoundError:
        report[f"dist_{dist}"] = None

# --- disk and RAM ---
for p in ["/kaggle/working", "/kaggle/input", "/tmp", "."]:
    if os.path.exists(p):
        report[f"disk_free_gb[{p}]"] = round(shutil.disk_usage(p).free / 2**30, 1)
try:
    with open("/proc/meminfo") as f:
        mem = {line.split(":")[0]: int(line.split()[1]) for line in f if ":" in line}
    report["ram_total_gb"] = round(mem["MemTotal"] / 2**20, 1)
    report["ram_available_gb"] = round(mem["MemAvailable"] / 2**20, 1)
except Exception as e:  # noqa: BLE001
    report["ram"] = f"unavailable ({type(e).__name__})"

# --- internet / pip ---
try:
    socket.create_connection(("pypi.org", 443), timeout=8).close()
    report["tcp_pypi_443"] = "reachable"
except Exception as e:  # noqa: BLE001
    report["tcp_pypi_443"] = f"unreachable ({type(e).__name__})"
with tempfile.TemporaryDirectory() as d:
    code, out = sh([sys.executable, "-m", "pip", "download", "--no-deps", "--no-cache-dir", "--quiet",
                    "--timeout", "15", "--retries", "0", "-d", d, "six"])
    report["pip_download"] = "ok" if code == 0 and os.listdir(d) else f"failed: {out[-300:]}"

# --- input mounts (names only) ---
inp = "/kaggle/input"
report["kaggle_input_entries"] = sorted(os.listdir(inp))[:50] if os.path.isdir(inp) else "no /kaggle/input"

for k, v in report.items():
    print(f"{k}: {v}")
out_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
with open(os.path.join(out_dir, "env_check.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, default=str)
