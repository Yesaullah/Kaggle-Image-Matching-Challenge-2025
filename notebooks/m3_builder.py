# M3 builder. Runs on Kaggle with internet ON (CPU session). Its output is attached offline to the smoke
# notebook (and later to the submission notebook) with --kernel-source:
#   weights/   flexglue.pth (sha256-checked) with DINOv3_LICENSE.md and a notice
#   wheels/    FlexGlue, LightGlue, DaD at pinned commits, plus dependency wheels (installed offline only if missing)
#   cache/     TORCH_HOME holding the DaD and ALIKED checkpoints
#   licenses/  upstream licence texts
#   build_manifest.json
# The output contains DINOv3-licensed weights: keep this notebook PRIVATE.
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from importlib import metadata
from pathlib import Path

WORK = Path(os.environ.get("M3_WORK", "/kaggle/working"))

COMMITS = {
    "FlexGlue": ("https://github.com/cvg/FlexGlue.git", "99920296d082c9405ebfd612d674efe288e74881"),
    "LightGlue": ("https://github.com/cvg/LightGlue.git", "5a650c444718caffc2669dc0094cde908f42dd73"),
    "DaD": ("https://github.com/Parskatt/DaD.git", "41b9e86a1a3ae52128485cc1094aa4952ef489ba"),
}
RELEASE = "https://github.com/cvg/FlexGlue/releases/download/v0.1/"
WEIGHTS_SHA256 = "d7371f743b8cdc4adf723c2aa05b181587fe4bc177fced139697975dff790068"
# Dependency wheels are always fetched, whatever this (CPU) image has: the GPU image may differ.
DEPS = ["pycolmap==4.2.1", "kornia", "kornia-rs", "einops"]
# Python of the GPU image if env_check shows it differs from this image's, else "".
TARGET_PYTHON = ""
LICENSE_URLS = {
    "FlexGlue_LICENSE.txt": "https://raw.githubusercontent.com/cvg/FlexGlue/{FlexGlue}/LICENSE",
    "LightGlue_LICENSE.txt": "https://raw.githubusercontent.com/cvg/LightGlue/{LightGlue}/LICENSE",
    "DaD_LICENSE.txt": "https://raw.githubusercontent.com/Parskatt/DaD/{DaD}/LICENSE",
    "ALIKED_LICENSE.txt": "https://raw.githubusercontent.com/Shiaoming/ALIKED/main/LICENSE",
}

manifest = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def log(msg):
    print(f"[builder {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save():
    (WORK / "build_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def run(cmd, **kw):
    log("$ " + " ".join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, tries=4):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for i in range(1, tries + 1):
        try:
            log(f"download {url} (try {i})")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
                expected = r.headers.get("Content-Length")
            if expected and tmp.stat().st_size != int(expected):
                raise OSError(f"short download: {tmp.stat().st_size} of {expected} bytes")
            tmp.replace(dest)
            return
        except Exception as e:  # noqa: BLE001
            log(f"  failed: {type(e).__name__}: {e}")
            tmp.unlink(missing_ok=True)
            if i == tries:
                raise
            time.sleep(10 * i)


def versions(names):
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


WORK.mkdir(parents=True, exist_ok=True)
import torch  # noqa: E402

manifest["builder_env"] = {
    "python": sys.version, "platform": platform.platform(), "libc": " ".join(platform.libc_ver()),
    "cpu_count": os.cpu_count(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
    "dists": versions(["torch", "torchvision", "numpy", "opencv-python", "opencv-python-headless", "pillow", "kornia",
                       "kornia-rs", "einops", "packaging", "matplotlib", "pycolmap", "lightglue"]),
}
log(json.dumps(manifest["builder_env"], indent=2))
socket.create_connection(("github.com", 443), timeout=15).close()  # fail early: internet must be on
save()

# --- licence texts first: the weights must never sit in the output without them ---
weights_dir = WORK / "weights"
license_dir = WORK / "licenses"
dinov3 = weights_dir / "DINOv3_LICENSE.md"
download(RELEASE + "DINOv3_LICENSE.md", dinov3)
repo_copy = license_dir / "DINOv3_LICENSE_repo_commit.md"
download(f"https://raw.githubusercontent.com/cvg/FlexGlue/{COMMITS['FlexGlue'][1]}/DINOv3_LICENSE.md", repo_copy)
if "DINOv3 License" not in dinov3.read_text(encoding="utf-8", errors="replace"):
    raise SystemExit("the downloaded DINOv3 licence does not look like the licence text")
manifest["dinov3_license"] = {
    "release_sha256": sha256(dinov3), "repo_sha256": sha256(repo_copy), "bytes": dinov3.stat().st_size,
    "release_equals_repo_ignoring_line_endings":
        dinov3.read_text(encoding="utf-8").split() == repo_copy.read_text(encoding="utf-8").split(),
}
manifest["licenses_missing"] = []
for name, url in LICENSE_URLS.items():
    try:
        download(url.format(**{k: v[1] for k, v in COMMITS.items()}), license_dir / name)
    except Exception as e:  # noqa: BLE001
        manifest["licenses_missing"].append(f"{name}: {type(e).__name__}: {e}")
(weights_dir / "NOTICE.txt").write_text(
    "flexglue.pth is FlexGlue release v0.1 (https://github.com/cvg/FlexGlue). Its DINOv3 ConvNeXt-B backbone\n"
    "(extractor.backbone.*) is distributed under the DINOv3 License, copied here as DINOv3_LICENSE.md.\n"
    "All other weights are MIT licensed by the FlexGlue authors. Private copy for one competition team.\n",
    encoding="utf-8")
save()

# --- weights ---
weights = weights_dir / "flexglue.pth"
t0 = time.time()
download(RELEASE + "flexglue.pth", weights)
digest = sha256(weights)
if digest != WEIGHTS_SHA256:
    weights.unlink()
    raise SystemExit(f"flexglue.pth sha256 mismatch: {digest} != {WEIGHTS_SHA256}")
manifest["weights"] = {"sha256": digest, "bytes": weights.stat().st_size, "download_s": round(time.time() - t0, 1)}
log(f"weights ok: {manifest['weights']}")
save()

# --- wheels ---
wheels = WORK / "wheels"
wheels.mkdir(exist_ok=True)
manifest["packages"] = {}
for name, (url, commit) in COMMITS.items():
    before = set(wheels.glob("*.whl"))
    run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-cache-dir", "-w", wheels, f"git+{url}@{commit}"])
    new = sorted(p.name for p in set(wheels.glob("*.whl")) - before)
    manifest["packages"][name] = {"url": url, "commit": commit, "wheels": new}
    save()
own = f"{sys.version_info.major}.{sys.version_info.minor}"
target = TARGET_PYTHON or own
platforms = []
for p in ["manylinux_2_28_x86_64", "manylinux_2_27_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64"]:
    platforms += ["--platform", p]
# Wheels for the GPU image's Python, and for this image's own Python so that the install below can work here.
for py in dict.fromkeys([target, own]):
    run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:", "--no-cache-dir", "-d", wheels,
         "--python-version", py, "--implementation", "cp", "--abi", "cp" + py.replace(".", ""), "--abi", "abi3",
         "--abi", "none", *platforms, *DEPS])
manifest["wheel_target_python"] = target
manifest["wheels"] = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(wheels.glob("*.whl"))}
save()

# --- install here (CPU image), then fill the torch cache by building the detectors once ---
ours = [wheels / w for p in manifest["packages"].values() for w in p["wheels"]]
run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--force-reinstall", *ours])
have = versions(["pycolmap", "kornia", "kornia-rs", "einops"])
missing = [n for n, v in have.items() if v is None]
if missing:
    run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", wheels, *missing])
manifest["installed_in_builder"] = missing

cache = WORK / "cache"
env = {**os.environ, "TORCH_HOME": str(cache / "torch"), "HF_HOME": str(cache / "hf")}
check = f"""
import torch
from lightglue import ALIKED
import dad
from flexglue import FlexGlue
ALIKED(origin="corner", max_num_keypoints=512, detection_threshold=0.0).eval()
dad.load_DaD()
model = FlexGlue(weights={str(weights)!r}, mp="float16")  # strict load of the packaged file, on CPU
print("matcher parameters", sum(p.numel() for p in model.parameters()))
"""
run([sys.executable, "-c", check], env=env)
manifest["cache"] = {p.relative_to(cache).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                     for p in sorted(cache.rglob("*")) if p.is_file()}
names = {Path(k).name for k in manifest["cache"]}
if not {"dad.pth", "aliked-n16.pth"} <= names:
    raise SystemExit(f"expected dad.pth and aliked-n16.pth in the torch cache, found {sorted(names)}")

manifest["output_files"] = sum(1 for p in WORK.rglob("*") if p.is_file())
manifest["output_bytes"] = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
log(json.dumps(manifest, indent=2))
log("BUILD OK")
