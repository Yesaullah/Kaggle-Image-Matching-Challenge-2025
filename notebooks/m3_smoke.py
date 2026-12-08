# M3 smoke test: can FlexGlue run correctly, offline, on a Kaggle T4, and how fast is it?
# Push with internet OFF, GPU T4 x2, --competition and --kernel-source <owner>/imc-m3-builder.
# Each section is independent where possible and results are saved to m3_results.json after every section.
# The script always exits 0, so that results survive a failed section: read "sections" and "failed_sections".
#
# Local dry run (CPU, random weights, synthetic images): set M3_LOCAL=1, M3_INPUT, M3_WORK.
import csv
import gc
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from importlib import import_module, invalidate_caches, metadata
from pathlib import Path

LOCAL = os.environ.get("M3_LOCAL") == "1"
INPUT = Path(os.environ.get("M3_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("M3_WORK", "/kaggle/working"))
# A fresh writable cache; TORCH_HOME and HF_HOME point here and nowhere else.
CACHE = Path(tempfile.mkdtemp(prefix="m3cache_"))
os.environ["TORCH_HOME"] = str(CACHE / "torch")
os.environ["HF_HOME"] = str(CACHE / "hf")
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

WEIGHTS_SHA256 = "d7371f743b8cdc4adf723c2aa05b181587fe4bc177fced139697975dff790068"
DEADLINE_S = float(os.environ.get("M3_DEADLINE_S", 50 * 60))  # keep below the push --timeout
KP_LO, KP_HI = (256, 512) if LOCAL else (4096, 10000)
WARMUP = 1 if LOCAL else 5
# A CPU dry run uses a tiny descriptor input; on Kaggle the model defaults (512 x 512) are kept.
FLEXGLUE_KW = {"describe_resize": (128, 128)} if LOCAL else {}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
START = time.time()
R = {"sections": {}, "failed_sections": [], "local_dry_run": LOCAL, "kp_budgets": [KP_LO, KP_HI]}
G = {}  # objects shared between sections

# Pass criteria for the correctness section, fixed before any result was seen.
CRITERIA = {
    "fp16_vs_fp32_median_match_jaccard_min": 0.98,
    "fp16_vs_fp32_median_abs_covisibility_diff_max": 0.01,
    "same_scene_median_rotation_error_deg_max": 10.0,
    "covisibility_median_gap_same_minus_nonsame_min": 0.3,
    "covisibility_auc_same_vs_cross_dataset_min": 0.95,
}

# ---------- helpers shared with the two-GPU worker processes (exec'd here, written to a file there) ----------
HELPERS = r'''
def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def read_rgb(path):
    # Stored pixel order (EXIF orientation ignored), as COLMAP reads images.
    im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise IOError(f"cannot read {path}")
    return np.ascontiguousarray(im[..., ::-1])


def to_image_tensor(rgb):
    """(3, H, W) float in [0, 1] on the device; uint8 is transferred, converted there."""
    return torch.from_numpy(rgb).to(DEV).permute(2, 0, 1).float().div_(255)


def dad_prepare(dad_model, rgb):
    """The steps of DaD's load_image, from an already decoded array."""
    pil = Image.fromarray(rgb)
    w, h = pil.size
    scale = dad_model.resize / max(w, h)
    w2, h2 = int((scale * w) // 8 * 8), int((scale * h) // 8 * 8)
    arr = np.array(pil.resize((w2, h2))) / 255.0
    return dad_model.normalizer(torch.from_numpy(arr).permute(2, 0, 1)).float().to(DEV)[None]


def dad_infer(dad_model, tensor, rgb, n):
    """Keypoints (1, n, 2) in corner pixels of the original image, best first, and their probabilities."""
    out = dad_model.detect({"image": tensor}, num_keypoints=n)
    h, w = rgb.shape[:2]
    return dad_model.to_pixel_coords(out["keypoints"], h, w).float(), out["keypoint_probs"]


def dad_detect(dad_model, rgb, n):
    return dad_infer(dad_model, dad_prepare(dad_model, rgb), rgb, n)


def describe(matcher, rgb):
    # descriptor.describe() ignores the matcher's describe_resize, so it is passed explicitly
    out = matcher.descriptor.describe(to_image_tensor(rgb), resize=matcher.conf.describe_resize)
    return {"features": out["features"], "image_size": out["image_size"]}


def shrink_for_cpu(dad_model, aliked_models=()):
    """Local CPU dry run only: small detector inputs and no float16 autocast (very slow on a CPU)."""
    dad_model.resize = 256
    for module in dad_model.modules():
        if hasattr(module, "amp"):
            module.amp = False
    for model in aliked_models:
        model.preprocess_conf = {"resize": 256}


def to_device(d, device):
    return {k: v.to(device) for k, v in d.items()}


def result_to_host(pred):
    return (pred["matches0"].cpu(), pred["matching_scores0"].cpu(), pred["covisibility_score"].cpu())
'''
exec(HELPERS)  # noqa: S102


def log(msg):
    print(f"[m3 {time.time() - START:7.1f}s] {msg}", flush=True)


def save():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "m3_results.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")


def run_section(name, fn, needs=(), min_seconds=60):
    if LOCAL and name in os.environ.get("M3_SKIP", "").split(","):
        return
    left = DEADLINE_S - (time.time() - START)
    bad = [n for n in needs if R["sections"].get(n, {}).get("status") != "ok"]
    if bad or left < (0 if LOCAL else min_seconds):
        why = f"needs {bad}" if bad else f"only {left:.0f}s left"
        R["sections"][name] = {"status": f"skipped: {why}"}
        R["failed_sections"].append(name)
        log(f"== {name}: SKIPPED ({why})")
        save()
        return
    log(f"== {name}")
    t0 = time.time()
    try:
        with torch.inference_mode():
            out = fn()
        R[name] = out
        R["sections"][name] = {"status": "ok", "seconds": round(time.time() - t0, 1)}
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        R["sections"][name] = {"status": "failed", "seconds": round(time.time() - t0, 1), "traceback": tb}
        R["failed_sections"].append(name)
        log(tb)
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    log(f"== {name}: {R['sections'][name]['status']} in {time.time() - t0:.1f}s")
    save()


def sh(cmd, timeout=600):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors="replace", timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


def stats(values_ms, skip=0):
    v = np.asarray(values_ms[skip:] if len(values_ms) > skip else values_ms, float)
    if not len(v):
        return {"n": 0}
    return {"n": len(v), "median": round(float(np.median(v)), 2), "p90": round(float(np.percentile(v, 90)), 2),
            "mean": round(float(v.mean()), 2), "min": round(float(v.min()), 2), "max": round(float(v.max()), 2)}


def timed(fn):
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    return out, (time.perf_counter() - t0) * 1000


def mem_reset():
    if DEV == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return torch.cuda.memory_allocated()
    return 0


def mem_peak(baseline=0):
    if DEV != "cuda":
        return None
    a, r = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    return {"peak_alloc_gib": round(a / 2**30, 3), "peak_reserved_gib": round(r / 2**30, 3),
            "baseline_alloc_gib": round(baseline / 2**30, 3), "peak_above_baseline_gib": round((a - baseline) / 2**30, 3)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def dist_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def cache_listing():
    return {p.relative_to(CACHE).as_posix(): p.stat().st_size for p in sorted(CACHE.rglob("*")) if p.is_file()}


# ---------- sections ----------

def sec_env():
    out = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
           "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(), "cpu_count": os.cpu_count(),
           "torch_threads": torch.get_num_threads(), "opencv": cv2.__version__, "numpy": np.__version__}
    out["gpus"] = [{"name": torch.cuda.get_device_name(i), "capability": list(torch.cuda.get_device_capability(i)),
                    "total_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2)}
                   for i in range(torch.cuda.device_count())]
    if shutil.which("nvidia-smi"):
        out["nvidia_smi"] = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                                "--format=csv,noheader"])[1]
    net = {}
    for host in ["github.com", "pypi.org", "huggingface.co"]:
        try:
            socket.create_connection((host, 443), timeout=5).close()
            net[host] = "REACHABLE"
        except Exception as e:  # noqa: BLE001
            net[host] = f"unreachable ({type(e).__name__})"
    out["internet"] = net
    if not LOCAL:
        up = [h for h, v in net.items() if v == "REACHABLE"]
        assert not up, f"internet is ON ({up}): this run would not prove offline operation; push with internet off"
    log(json.dumps(out, indent=1))
    return out


def sec_mounts():
    tree = []
    for root, dirs, files in os.walk(INPUT):
        depth = len(Path(root).relative_to(INPUT).parts)
        tree.append(f"{Path(root).relative_to(INPUT).as_posix()}/  ({len(dirs)} dirs, {len(files)} files)")
        if depth >= 4:
            dirs[:] = []
        dirs.sort()
    weights = sorted(INPUT.rglob("flexglue.pth"))
    labels = sorted(INPUT.rglob("train_labels.csv"))
    out = {"tree": tree[:80], "weights_found": [str(p) for p in weights], "labels_found": [str(p) for p in labels]}
    log(json.dumps(out, indent=1))
    assert len(weights) == 1, f"expected one flexglue.pth under {INPUT}, found {weights}"
    G["weights"] = weights[0]
    G["builder"] = weights[0].parent.parent
    assert (G["builder"] / "cache").is_dir(), "builder output has no cache/ folder"
    assert (G["weights"].parent / "DINOv3_LICENSE.md").is_file(), "licence text missing beside the weights"
    if labels:
        G["labels"] = labels[0]
        G["train"] = labels[0].parent / "train"
    manifest = G["builder"] / "build_manifest.json"
    if manifest.is_file():
        out["build_manifest"] = json.loads(manifest.read_text(encoding="utf-8"))
    return out


def sec_install():
    out = {"before": {n: dist_version(n) for n in ["torch", "torchvision", "numpy", "opencv-python",
                                                   "opencv-python-headless", "pillow", "kornia", "kornia-rs", "einops",
                                                   "pycolmap", "lightglue", "flexglue", "dad-detector"]}}
    if not LOCAL:
        wheels = G["builder"] / "wheels"
        ours = sorted(p for p in wheels.glob("*.whl") if p.name.startswith(("flexglue-", "lightglue-", "dad_detector-")))
        assert len(ours) == 3, f"expected 3 package wheels, found {[p.name for p in ours]}"
        missing = [n for n in ["pycolmap", "kornia", "kornia-rs", "einops"] if out["before"][n] is None]
        pip = [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps"]
        commands = [[*pip, "--force-reinstall", *ours]]
        if missing:
            commands.append([*pip, "--find-links", wheels, *missing])
        out["installed_missing"] = missing
        out["pip"] = []
        for cmd in commands:
            code, text = sh(cmd)
            out["pip"].append({"cmd": " ".join(map(str, cmd)), "exit": code, "output": text[-3000:]})
            log(text[-1500:])
            assert code == 0, "pip install failed"
        invalidate_caches()
    out["after"] = {n: dist_version(n) for n in out["before"]}
    assert out["after"]["torch"] == out["before"]["torch"], "pip replaced torch"
    out["imports"] = {}
    for mod in ["torchvision", "kornia", "einops", "PIL", "pycolmap", "lightglue", "dad", "flexglue"]:
        # first in a fresh process, so a crash is reported rather than killing the run
        code, text = sh([sys.executable, "-c", f"import {mod} as m; print(getattr(m, '__version__', ''), m.__file__)"])
        out["imports"][mod] = f"ok {text.splitlines()[-1]}" if code == 0 else f"FAILED {text[-800:]}"
    log(json.dumps(out["imports"], indent=1))
    required = ["kornia", "einops", "lightglue", "dad", "flexglue"] + ([] if LOCAL else ["pycolmap"])
    assert all(out["imports"][m].startswith("ok") for m in required), "a required import failed"
    try:
        from packaging.requirements import Requirement

        unmet = []
        for dist in ["flexglue", "lightglue", "dad-detector", "kornia", "pycolmap"]:
            if dist_version(dist) is None:
                continue
            for line in metadata.requires(dist) or []:
                req = Requirement(line)
                if req.marker and not req.marker.evaluate({"extra": ""}):
                    continue
                have = dist_version(req.name)
                if req.name == "opencv-python" and have is None:
                    have = dist_version("opencv-python-headless")
                if have is None or not req.specifier.contains(have, prereleases=True):
                    unmet.append(f"{dist} wants {req} but found {have}")
        out["unmet_requirements"] = unmet
        log(f"unmet requirements: {unmet}")
    except ImportError as e:
        out["unmet_requirements"] = f"not checked: {e}"
    if out["imports"]["pycolmap"].startswith("ok"):
        pycolmap = import_module("pycolmap")
        out["pycolmap_api"] = {n: hasattr(pycolmap, n) for n in
                               ["Database", "incremental_mapping", "verify_matches", "estimate_fundamental_matrix"]}
    globals()["Image"] = import_module("PIL.Image")
    return out


def sec_cache():
    src = G["builder"] / "cache"
    for p in src.rglob("*"):
        if p.is_file():
            dest = CACHE / p.relative_to(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)  # contents only: mounted files may be read-only
    G["cache_before"] = cache_listing()
    out = {"cache_dir": str(CACHE), "TORCH_HOME": os.environ["TORCH_HOME"], "HF_HOME": os.environ["HF_HOME"],
           "files": G["cache_before"]}
    log(json.dumps(out, indent=1))
    return out


def load_flexglue():
    FlexGlue = import_module("flexglue").FlexGlue
    assert Path(G["weights"]).is_file()  # a missing path would silently become a URL download
    t0 = time.perf_counter()
    model = FlexGlue(weights=str(G["weights"]), mp="float16", **FLEXGLUE_KW).eval()
    t1 = time.perf_counter()
    model.to(DEV)
    sync()
    return model, {"construct_s": round(t1 - t0, 2), "to_device_s": round(time.perf_counter() - t1, 2),
                   "total_s": round(time.perf_counter() - t0, 2)}


def sec_load():
    out = {}
    base = mem_reset()
    model, out["flexglue_first"] = load_flexglue()  # first read of the mounted file
    out["flexglue_memory"] = mem_peak(base)
    out["flexglue_resident_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3) if DEV == "cuda" else None
    del model
    gc.collect()
    G["matcher"], out["flexglue_second"] = load_flexglue()
    m = G["matcher"]
    out["parameters"] = {"total": sum(p.numel() for p in m.parameters()),
                         "descriptor": sum(p.numel() for p in m.descriptor.parameters())}
    out["parameter_dtypes"] = sorted({str(p.dtype) for p in m.parameters()})
    out["conf"] = {k: str(v) for k, v in vars(m.conf).items()}
    dad = import_module("dad")
    t0 = time.perf_counter()
    G["dad"] = dad.load_DaD()  # default URL; offline this must be served by TORCH_HOME
    G["dad"].eval()
    sync()
    out["dad_load_s"] = round(time.perf_counter() - t0, 2)
    ALIKED = import_module("lightglue").ALIKED
    t0 = time.perf_counter()
    for n in (KP_LO, KP_HI):
        G[f"aliked{n}"] = ALIKED(origin="corner", max_num_keypoints=n, detection_threshold=0.0).eval().to(DEV)
    sync()
    out["aliked_load_s_two_instances"] = round(time.perf_counter() - t0, 2)
    if LOCAL:
        shrink_for_cpu(G["dad"], [G[f"aliked{n}"] for n in (KP_LO, KP_HI)])
    out["detector_parameters"] = {"dad": sum(p.numel() for p in G["dad"].parameters()),
                                  "aliked": sum(p.numel() for p in G[f"aliked{KP_LO}"].parameters())}
    out["all_models_resident_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3) if DEV == "cuda" else None
    log(json.dumps(out, indent=1))
    return out


def sec_weights_hash():
    t0 = time.perf_counter()
    digest = sha256(G["weights"])
    out = {"sha256": digest, "matches_expected": digest == WEIGHTS_SHA256, "bytes": G["weights"].stat().st_size,
           "hash_s": round(time.perf_counter() - t0, 1)}
    log(json.dumps(out))
    if not LOCAL:
        assert out["matches_expected"], "mounted weights do not match the expected sha256"
    return out


def sec_source_audit():
    pattern = re.compile(r"torch\.hub|load_state_dict_from_url|urllib|\brequests\b|bfloat16")
    out = {}
    for pkg in ["flexglue", "lightglue", "dad"]:
        root = Path(import_module(pkg).__file__).parent
        hits = []
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root).with_suffix("")
            module = ".".join([pkg, *rel.parts]).removesuffix(".__init__")
            for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pattern.search(line):
                    hits.append({"file": f"{pkg}/{rel.as_posix()}.py", "line": i, "text": line.strip()[:200],
                                 "module_loaded": module in sys.modules})
        out[pkg] = hits
        for h in hits:
            log(f"{'LOADED ' if h['module_loaded'] else 'unused '}{h['file']}:{h['line']}: {h['text']}")
    return out


# ---------- images, pairs, geometry ----------

def load_labels():
    if "label_rows" not in G:
        rows = []
        with open(G["labels"], newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                R_ = np.array([float(x) for x in row["rotation_matrix"].split(";")]).reshape(3, 3)
                t = np.array([float(x) for x in row["translation_vector"].split(";")])
                rows.append({"dataset": row["dataset"], "scene": row["scene"], "rel": f"{row['dataset']}/{row['image']}",
                             "R": R_, "t": t})
        G["label_rows"] = rows
    return G["label_rows"]


def rotation_angle(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def select_pairs():
    rng = np.random.default_rng(0)
    rows = load_labels()
    scenes = {}
    for r in rows:
        if (G["train"] / r["rel"]).is_file():
            scenes.setdefault((r["dataset"], r["scene"]), []).append(r)
    pairs = []

    def add(category, a, b, **extra):
        pairs.append({"category": category, "a": a["rel"], "b": b["rel"],
                      "scenes": f"{a['dataset']}/{a['scene']} | {b['dataset']}/{b['scene']}", **extra})

    per_scene = 1 if LOCAL else 4
    same = [("ETs", "ET"), ("ETs", "another_ET"), ("stairs", "stairs_split_1"), ("stairs", "stairs_split_2"),
            ("imc2023_haiper", "fountain"), ("imc2023_haiper", "bike"),
            ("pt_brandenburg_british_buckingham", "brandenburg_gate"), ("pt_sacrecoeur_trevi_tajmahal", "trevi_fountain"),
            ("imc2024_lizard_pond", "lizard"), ("fbk_vineyard", "vineyard_split_1"), ("amy_gardens", "peach"),
            ("imc2023_heritage", "dioscuri")]
    for key in same:
        members = [r for r in scenes.get(key, []) if np.isfinite(r["R"]).all()]
        used, found = set(), 0
        for i in rng.permutation(len(members)):
            a = members[i]
            if a["rel"] in used:
                continue
            # views 5 to 45 degrees apart, then the nearest camera centre, so that the two images overlap
            for lo, hi in [(5, 45), (2, 90)]:
                near = [(np.linalg.norm(-a["R"].T @ a["t"] + b["R"].T @ b["t"]), j, b) for j, b in enumerate(members)
                        if b["rel"] not in used and b is not a and lo <= rotation_angle(a["R"], b["R"]) <= hi]
                if near:
                    break
            if not near:
                continue
            b = min(near, key=lambda x: x[:2])[2]
            used |= {a["rel"], b["rel"]}
            add("same_scene", a, b, gt_angle_deg=round(rotation_angle(a["R"], b["R"]), 1))
            found += 1
            if found == per_scene:
                break

    def cross(category, k0, k1, n):
        a, b = scenes.get(k0, []), scenes.get(k1, [])
        if not a or not b:
            return
        for i, j in zip(rng.choice(len(a), n), rng.choice(len(b), n)):
            add(category, a[i], b[j])

    n = 1 if LOCAL else 4
    pt, her = "pt_brandenburg_british_buckingham", "imc2023_heritage"
    tj = "pt_sacrecoeur_trevi_tajmahal"
    cross("cross_within_folder", ("ETs", "ET"), ("ETs", "another_ET"), n)
    cross("cross_within_folder", (pt, "brandenburg_gate"), (pt, "british_museum"), n)
    cross("cross_within_folder", (tj, "trevi_fountain"), (tj, "taj_mahal"), n)
    cross("cross_within_folder", ("imc2023_haiper", "fountain"), ("imc2023_haiper", "bike"), n)
    cross("cross_within_folder", (her, "dioscuri"), (her, "cyprus"), n)
    cross("cross_within_folder", ("imc2024_lizard_pond", "lizard"), ("imc2024_lizard_pond", "pond"), n)
    # splits of one place that may look alike or truly overlap: reported separately, not counted as negatives
    cross("lookalike_splits", ("stairs", "stairs_split_1"), ("stairs", "stairs_split_2"), n)
    cross("lookalike_splits", ("fbk_vineyard", "vineyard_split_1"), ("fbk_vineyard", "vineyard_split_2"), n)
    others = [("ETs", "ET"), ("stairs", "stairs_split_1"), ("amy_gardens", "peach"), (pt, "brandenburg_gate"),
              ("imc2023_haiper", "fountain"), ("fbk_vineyard", "vineyard_split_1"), (tj, "taj_mahal"),
              ("imc2024_lizard_pond", "pond")]
    for i, k0 in enumerate(others):
        cross("cross_dataset", k0, others[(i + 3) % len(others)], 1 if LOCAL else 2)
    for dataset, scene_names, count in [("ETs", ["ET", "another_ET"], 2), (her, ["dioscuri", "wall"], 2),
                                        ("imc2024_lizard_pond", ["lizard", "pond"], 1)]:
        outliers = scenes.get((dataset, "outliers"), [])[:1 if LOCAL else 3]
        for o in outliers:
            for s in scene_names:
                members = scenes.get((dataset, s), [])
                if members:
                    for j in rng.choice(len(members), 1 if LOCAL else count):
                        add("outlier", o, members[j])
    return pairs


def entry(rel):
    """Per-image cache on the host: size, descriptor map, keypoints by (detector, budget)."""
    store = G.setdefault("store", {})
    if rel not in store:
        rgb = read_rgb(G["train"] / rel)
        store[rel] = {"size": (rgb.shape[1], rgb.shape[0]), "desc": to_device(describe(G["matcher"], rgb), "cpu"),
                      "kp": {}}
    return store[rel]


def keypoints(rel, n, det="dad"):
    e = entry(rel)
    if (det, n) not in e["kp"]:
        rgb = read_rgb(G["train"] / rel)
        if det == "dad":
            kp = dad_detect(G["dad"], rgb, n)[0]
        else:
            kp = G[f"aliked{n}"].extract(to_image_tensor(rgb))["keypoints"]
        e["kp"][(det, n)] = kp.cpu()
    return e["kp"][(det, n)]


def inputs(rel, n, device=DEV, det="dad"):
    kp = keypoints(rel, n, det)
    return {k: v.to(device) for k, v in {**entry(rel)["desc"], "keypoints": kp}.items()}


def match_set(pred):
    m = pred["matches0"][0].cpu().numpy()
    i = np.nonzero(m > -1)[0]
    return np.stack([i, m[i]], 1)


def compare(p16, p32):
    a, b = match_set(p16), match_set(p32)
    sa, sb = set(map(tuple, a.tolist())), set(map(tuple, b.tolist()))
    common = sorted(sa & sb)
    diff = [0.0]
    if common:
        i = torch.tensor([c[0] for c in common])
        diff = (p16["matching_scores0"][0].cpu()[i] - p32["matching_scores0"][0].cpu()[i]).abs().tolist()
    finite = all(bool(torch.isfinite(p[k]).all()) for p in (p16, p32)
                 for k in ("matching_scores0", "covisibility_score", "p2d0_i1", "p2d1_i0"))
    return {"n_fp16": len(sa), "n_fp32": len(sb), "jaccard": len(sa & sb) / len(sa | sb) if sa | sb else 1.0,
            "score_diff_median": float(np.median(diff)), "score_diff_max": float(max(diff)),
            "covis_fp16": float(p16["covisibility_score"][0]), "covis_fp32": float(p32["covisibility_score"][0]),
            "finite": finite}


def geometry(pred, d0, d1, gt=None):
    """F-matrix MAGSAC inliers at 2 px of a 1024 px long side; rotation error from E with assumed f."""
    m = match_set(pred)
    size0, size1 = d0["image_size"][0].cpu().numpy(), d1["image_size"][0].cpu().numpy()
    out = {"matches": len(m), "inliers": 0, "inlier_ratio": 0.0}
    if gt is not None:
        out["rotation_error_deg"] = None
    if len(m) < 8:
        return out
    p0 = d0["keypoints"][0].cpu().numpy()[m[:, 0]].astype(np.float64)
    p1 = d1["keypoints"][0].cpu().numpy()[m[:, 1]].astype(np.float64)
    thr = 2.0 * float(max(size0.max(), size1.max())) / 1024
    cv2.setRNGSeed(0)
    F, mask = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, thr, 0.999, 10000)
    if F is not None and mask is not None:
        out["inliers"] = int(mask.sum())
        out["inlier_ratio"] = float(mask.sum() / len(m))
    if gt is not None:
        f0, f1 = 1.2 * float(size0.max()), 1.2 * float(size1.max())  # assumed focal lengths
        n0, n1 = (p0 - size0 / 2) / f0, (p1 - size1 / 2) / f1
        cv2.setRNGSeed(0)
        E, mask_e = cv2.findEssentialMat(n0, n1, np.eye(3), method=cv2.USAC_MAGSAC, prob=0.999,
                                         threshold=thr / ((f0 + f1) / 2))
        if E is not None and E.shape[0] >= 3:
            _, Rot, _, _ = cv2.recoverPose(E[:3], n0, n1, np.eye(3), mask=mask_e.copy())
            out["rotation_error_deg"] = rotation_angle(Rot, gt)
    return out


def auc(pos, neg):
    if not pos or not neg:
        return None
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def sec_correctness():
    pairs = select_pairs()
    G["pairs"] = pairs
    matcher = G["matcher"]
    rows_by_rel = {r["rel"]: r for r in load_labels()}
    exif = {}
    rows = []
    for k, pair in enumerate(pairs):
        d0, d1 = inputs(pair["a"], KP_LO), inputs(pair["b"], KP_LO)
        p16 = matcher.match(d0, d1, sparse=True)
        p32 = matcher.match(d0, d1, sparse=True, mp=None)
        row = {**pair, **compare(p16, p32)}
        gt = None
        if pair["category"] == "same_scene":
            gt = rows_by_rel[pair["b"]]["R"] @ rows_by_rel[pair["a"]]["R"].T  # world-to-camera rotations
        row["geom_fp16"] = geometry(p16, d0, d1, gt)
        row["geom_fp32"] = geometry(p32, d0, d1, gt)
        rows.append(row)
        for rel in (pair["a"], pair["b"]):
            if rel not in exif:
                exif[rel] = Image.open(G["train"] / rel).getexif().get(274, 1)
        if k % 20 == 0:
            log(f"pair {k + 1}/{len(pairs)} {pair['category']} covis {row['covis_fp16']:.3f} "
                f"matches {row['n_fp16']} jaccard {row['jaccard']:.4f}")

    repeat = []
    for pair in [p for p in pairs if p["category"] == "same_scene"][:5]:
        d0, d1 = inputs(pair["a"], KP_LO), inputs(pair["b"], KP_LO)
        for mp in ("float16", None):
            a, b = (matcher.match(d0, d1, sparse=True, mp=mp) for _ in range(2))
            repeat.append({"mp": str(mp), "identical_matches": bool((a["matches0"] == b["matches0"]).all()),
                           "covis_diff": float((a["covisibility_score"] - b["covisibility_score"]).abs().max())})

    high = []
    for pair in [p for p in pairs if p["category"] == "same_scene"][::4][:12]:
        d0, d1 = inputs(pair["a"], KP_HI), inputs(pair["b"], KP_HI)
        p16 = matcher.match(d0, d1, sparse=True)
        p32 = matcher.match(d0, d1, sparse=True, mp=None)
        gt = rows_by_rel[pair["b"]]["R"] @ rows_by_rel[pair["a"]]["R"].T
        high.append({**pair, **compare(p16, p32), "geom_fp16": geometry(p16, d0, d1, gt)})

    aliked = []  # integration sanity only: detector scores are compared in M13, not here
    for pair in [p for p in pairs if p["category"] == "same_scene"]:
        d0, d1 = inputs(pair["a"], KP_LO, det="aliked"), inputs(pair["b"], KP_LO, det="aliked")
        p16 = matcher.match(d0, d1, sparse=True)
        gt = rows_by_rel[pair["b"]]["R"] @ rows_by_rel[pair["a"]]["R"].T
        aliked.append({**pair, "covis_fp16": float(p16["covisibility_score"][0]),
                       "geom_fp16": geometry(p16, d0, d1, gt)})

    def med(values):
        values = [v for v in values if v is not None]
        return round(float(np.median(values)), 4) if values else None

    def summarize(subset):
        c = [r["covis_fp16"] for r in subset]
        out = {"pairs": len(subset)}
        if not subset:
            return out
        out["covisibility"] = {"min": min(c), "p10": float(np.percentile(c, 10)), "median": float(np.median(c)),
                               "p90": float(np.percentile(c, 90)), "max": max(c),
                               "share_ge_0.8": float(np.mean(np.array(c) >= 0.8)),
                               "share_ge_0.9": float(np.mean(np.array(c) >= 0.9))}
        for key in ("matches", "inliers", "inlier_ratio"):
            out[f"median_{key}"] = med([r["geom_fp16"][key] for r in subset])
        if "rotation_error_deg" in subset[0]["geom_fp16"]:
            errs = [r["geom_fp16"]["rotation_error_deg"] for r in subset]
            out["median_rotation_error_deg"] = med([180.0 if e is None else e for e in errs])
            out["share_rotation_error_below_10deg"] = float(np.mean([e is not None and e < 10 for e in errs]))
            e32 = [r["geom_fp32"]["rotation_error_deg"] for r in subset if "geom_fp32" in r]
            if e32:
                out["median_rotation_error_deg_fp32"] = med([180.0 if e is None else e for e in e32])
        return out

    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    summary = {c: summarize(v) for c, v in by_cat.items()}
    summary["same_scene_per_scene"] = {
        s: summarize([r for r in by_cat.get("same_scene", []) if r["scenes"] == s])
        for s in sorted({r["scenes"] for r in by_cat.get("same_scene", [])})}
    pos = [r["covis_fp16"] for r in by_cat.get("same_scene", [])]
    summary["covisibility_auc_vs_same"] = {c: auc(pos, [r["covis_fp16"] for r in v]) for c, v in by_cat.items()
                                           if c != "same_scene"}
    precision = {}
    for name, subset in [(f"kp{KP_LO}", rows), (f"kp{KP_HI}_same_scene", high)]:
        if subset:
            precision[name] = {
                "pairs": len(subset), "median_jaccard": med([r["jaccard"] for r in subset]),
                "min_jaccard": min(r["jaccard"] for r in subset),
                "min_jaccard_pairs_with_50_matches": min([r["jaccard"] for r in subset if r["n_fp32"] >= 50], default=None),
                "median_abs_covis_diff": float(np.median([abs(r["covis_fp16"] - r["covis_fp32"]) for r in subset])),
                "max_abs_covis_diff": max(abs(r["covis_fp16"] - r["covis_fp32"]) for r in subset),
                "median_score_diff": med([r["score_diff_median"] for r in subset]),
                "max_score_diff": max(r["score_diff_max"] for r in subset),
                "total_matches_fp16": sum(r["n_fp16"] for r in subset),
                "total_matches_fp32": sum(r["n_fp32"] for r in subset),
                "all_finite": all(r["finite"] for r in subset)}
    summary["fp16_vs_fp32"] = precision
    summary[f"same_scene_kp{KP_HI}"] = summarize(high)
    summary["aliked_same_scene_sanity"] = summarize(aliked)
    summary["repeatability"] = repeat
    summary["exif_orientation_not_1"] = sum(v != 1 for v in exif.values())
    summary["images_checked"] = len(exif)

    verdict = {}
    p = precision.get(f"kp{KP_LO}", {})
    same = summary.get("same_scene", {})
    non = [r["covis_fp16"] for c in ("cross_within_folder", "cross_dataset", "outlier") for r in by_cat.get(c, [])]
    if p and pos and non:
        verdict["finite"] = all(v["all_finite"] for v in precision.values())
        verdict["fp16_jaccard"] = p["median_jaccard"] >= CRITERIA["fp16_vs_fp32_median_match_jaccard_min"]
        verdict["fp16_covisibility"] = (p["median_abs_covis_diff"]
                                        <= CRITERIA["fp16_vs_fp32_median_abs_covisibility_diff_max"])
        verdict["rotation_sanity"] = (same["median_rotation_error_deg"]
                                      <= CRITERIA["same_scene_median_rotation_error_deg_max"])
        verdict["covisibility_gap"] = (np.median(pos) - np.median(non)
                                       >= CRITERIA["covisibility_median_gap_same_minus_nonsame_min"])
        a = summary["covisibility_auc_vs_same"].get("cross_dataset")
        verdict["covisibility_auc"] = a is not None and a >= CRITERIA["covisibility_auc_same_vs_cross_dataset_min"]
        verdict = {k: bool(v) for k, v in verdict.items()}
    out = {"criteria": CRITERIA, "verdict": verdict, "summary": summary, "pairs": rows, "pairs_high": high,
           "pairs_aliked": aliked,
           "focal_assumption": "f = 1.2 * max(w, h), principal point at the image centre, no distortion",
           "inlier_threshold": "2 px at a 1024 px long side (scaled to the larger image), OpenCV USAC_MAGSAC on F"}
    log(json.dumps({"verdict": verdict, "summary": summary}, indent=1, default=str))
    return out


def safe_match(matcher, d0, d1, **conf):
    """Sparse match that tolerates empty keypoint sets: no matches, covisibility from the dense maps alone."""
    m, n = d0["keypoints"].shape[1], d1["keypoints"].shape[1]
    if m and n:
        return matcher.match(d0, d1, sparse=True, **conf)
    c = matcher.resolve_conf(conf)
    a, b = matcher.describe_inputs(d0, d1, c)
    context = matcher.decode_pair(a, b, c)
    f = d0["keypoints"]
    return {"matches0": f.new_full((1, m), -1, dtype=torch.long), "matches1": f.new_full((1, n), -1, dtype=torch.long),
            "matching_scores0": f.new_zeros((1, m)), "matching_scores1": f.new_zeros((1, n)),
            "covisibility_score": context.covisibility_score, "stop_layer": context.layer}


def sec_api_checks():
    matcher = G["matcher"]
    pairs = [p for p in G.get("pairs") or select_pairs() if p["category"] == "same_scene"]
    a, b = pairs[0]["a"], pairs[0]["b"]
    d0, d1 = inputs(a, KP_LO), inputs(b, KP_LO)
    out = {}
    f = d0["features"]
    out["descriptor_map"] = {"shape": list(f.shape), "dtype": str(f.dtype), "bytes": f.numel() * f.element_size(),
                             "bytes_if_fp16": f.numel() * 2}
    plain = matcher.descriptor.describe(to_image_tensor(read_rgb(G["train"] / a)))
    out["descriptor_describe_default_resize"] = {
        "matcher_describe_resize": list(matcher.conf.describe_resize),
        "descriptor_conf_resize": list(matcher.descriptor.conf.resize),
        "map_shape_without_resize_argument": list(plain["features"].shape)}
    base = matcher.match(d0, d1, sparse=True)
    out["output_keys"] = {k: (list(v.shape) if torch.is_tensor(v) else v) for k, v in base.items()}

    # descriptor reuse: image input against cached features
    ia = {"image": to_image_tensor(read_rgb(G["train"] / a))[None], "keypoints": d0["keypoints"]}
    ib = {"image": to_image_tensor(read_rgb(G["train"] / b))[None], "keypoints": d1["keypoints"]}
    from_images = matcher.match(ia, ib, sparse=True)
    out["cached_features_vs_image_input"] = {
        "identical_matches": bool((from_images["matches0"] == base["matches0"]).all()),
        "max_score_diff": float((from_images["matching_scores0"] - base["matching_scores0"]).abs().max()),
        "covis_diff": float((from_images["covisibility_score"] - base["covisibility_score"]).abs().max())}

    half0, half1 = ({**d, "features": d["features"].half()} for d in (d0, d1))
    try:
        matcher.match(half0, half1, sparse=True)
        out["fp16_features_direct"] = "accepted"
    except Exception as e:  # noqa: BLE001
        out["fp16_features_direct"] = f"rejected: {type(e).__name__}: {str(e)[:200]}"
    jac, cov = [], []
    for pair in pairs[:12]:
        x, y = inputs(pair["a"], KP_LO), inputs(pair["b"], KP_LO)
        full = matcher.match(x, y, sparse=True)
        round_trip = matcher.match({**x, "features": x["features"].half().float()},
                                   {**y, "features": y["features"].half().float()}, sparse=True)
        c = compare(round_trip, full)
        jac.append(c["jaccard"])
        cov.append(abs(c["covis_fp16"] - c["covis_fp32"]))
    out["features_stored_fp16_then_cast_back"] = {"pairs": len(jac), "median_jaccard": float(np.median(jac)),
                                                  "min_jaccard": min(jac), "max_covis_diff": max(cov)}

    # symmetry: match(A, B) against match(B, A) transposed
    sym = []
    for pair in (G.get("pairs") or pairs)[::5][:20]:
        x, y = inputs(pair["a"], KP_LO), inputs(pair["b"], KP_LO)
        ab = matcher.match(x, y, sparse=True)
        ba = matcher.match(y, x, sparse=True)
        s1 = set(map(tuple, match_set(ab).tolist()))
        s2 = {(i, j) for j, i in match_set(ba).tolist()}
        sym.append({"category": pair["category"], "jaccard": len(s1 & s2) / len(s1 | s2) if s1 | s2 else 1.0,
                    "n_ab": len(s1), "n_ba": len(s2),
                    "covis_diff": float((ab["covisibility_score"] - ba["covisibility_score"]).abs().max())})
    out["swap_symmetry"] = {"pairs": len(sym), "median_jaccard": float(np.median([s["jaccard"] for s in sym])),
                            "min_jaccard": min(s["jaccard"] for s in sym),
                            "max_covis_diff": max(s["covis_diff"] for s in sym), "rows": sym}

    # one direction: keypoints in image 0 only
    one = matcher.match(d0, {k: v for k, v in d1.items() if k != "keypoints"}, sparse=True)
    out["one_direction_output"] = {k: (list(v.shape) if torch.is_tensor(v) else v) for k, v in one.items()}

    # zero and one keypoint
    def cut(d, n):
        return {**d, "keypoints": d["keypoints"][:, :n]}

    cases = []
    for n0, n1 in [(0, 100), (100, 0), (0, 0), (1, 100), (100, 1), (1, 1)]:
        for label, call in [
            ("raw sparse", lambda x, y: matcher.match(x, y, sparse=True)),
            ("raw default", lambda x, y: matcher.match(x, y)),
            ("raw sparse early-stop", lambda x, y: matcher.match(x, y, sparse=True, min_covisibility=0.8,
                                                                 early_stop_decay=0.2)),
            ("guarded", lambda x, y: safe_match(matcher, x, y)),
            ("guarded early-stop", lambda x, y: safe_match(matcher, x, y, min_covisibility=0.8, early_stop_decay=0.2)),
        ]:
            try:
                p = call(cut(d0, n0), cut(d1, n1))
                res = {"status": "ok", "matches": int((p["matches0"] > -1).sum()),
                       "covisibility": float(p["covisibility_score"][0])}
            except Exception as e:  # noqa: BLE001
                res = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:160]}"}
            cases.append({"n0": n0, "n1": n1, "call": label, **res})
    out["small_keypoint_sets"] = cases
    for c in cases:
        log(f"keypoints ({c['n0']}, {c['n1']}) {c['call']}: {c.get('error') or c['matches']}")

    try:
        import_module("flexglue").FlexGlue(weights=str(G["weights"]) + ".missing")
        out["missing_weights_path"] = "no error"
    except Exception as e:  # noqa: BLE001
        out["missing_weights_path"] = f"{type(e).__name__}: {str(e)[:200]}"

    # detectors: counts, ordering, prefix property, degenerate images
    rgb = read_rgb(G["train"] / a)
    det = {}
    lo, p_lo = dad_detect(G["dad"], rgb, KP_LO)
    hi, p_hi = dad_detect(G["dad"], rgb, KP_HI)
    det["dad"] = {"returned": [lo.shape[1], hi.shape[1]],
                  "probs_sorted_descending": bool((p_hi[0][1:] <= p_hi[0][:-1]).all()),
                  "nonzero_prob_at_high": int((p_hi[0] > 0).sum()),
                  "first_low_of_high_equals_low_share": float((hi[0, :KP_LO] == lo[0]).all(-1).float().mean())}
    t = to_image_tensor(rgb)
    flo, fhi = G[f"aliked{KP_LO}"].extract(t), G[f"aliked{KP_HI}"].extract(t)
    s = fhi["keypoint_scores"][0]
    det["aliked"] = {"returned": [flo["keypoints"].shape[1], fhi["keypoints"].shape[1]],
                     "scores_sorted_descending": bool((s[1:] <= s[:-1]).all()),
                     "score_inversions": int((s[1:] > s[:-1]).sum()),
                     "scores_above_0.01_at_high": int((s > 0.01).sum()),
                     "first_low_of_high_equals_low_share":
                         float((fhi["keypoints"][0, :KP_LO] == flo["keypoints"][0]).all(-1).float().mean())}
    for name, image in [("black_640x480", np.zeros((480, 640, 3), np.uint8)),
                        ("tiny_64x48", rgb[:48, :64].copy())]:
        res = {}
        for dname, fn in [("dad", lambda im: dad_detect(G["dad"], im, KP_LO)[0]),
                          ("aliked", lambda im: G[f"aliked{KP_LO}"].extract(to_image_tensor(im))["keypoints"])]:
            try:
                kp = fn(image)
                inside = ((kp >= 0) & (kp <= torch.tensor([image.shape[1], image.shape[0]], device=kp.device))).all()
                res[dname] = {"returned": kp.shape[1], "finite": bool(torch.isfinite(kp).all()), "inside": bool(inside)}
            except Exception as e:  # noqa: BLE001
                res[dname] = f"error: {type(e).__name__}: {str(e)[:200]}"
        det[name] = res
    out["detectors"] = det
    log(json.dumps({k: v for k, v in out.items() if k not in ("swap_symmetry", "small_keypoint_sets")}, indent=1))
    log(json.dumps({k: v for k, v in out["swap_symmetry"].items() if k != "rows"}))
    return out


def sec_coords():
    """Corner or centre coordinates? Rotate by 180 degrees: corner maps x to W - x, centre maps x to W - 1 - x."""
    matcher = G["matcher"]
    ALIKED = import_module("lightglue").ALIKED
    centre = ALIKED(origin="center", max_num_keypoints=KP_LO, detection_threshold=0.0).eval().to(DEV)
    if LOCAL:
        centre.preprocess_conf = {"resize": 256}
    rels, seen = [], set()
    for p in G.get("pairs") or select_pairs():
        dataset = p["a"].split("/")[0]
        if p["category"] == "same_scene" and dataset not in seen:
            seen.add(dataset)
            rels.append(p["a"])
    rels = rels[:2 if LOCAL else 8]
    detectors = {
        "dad (expect 0)": lambda im: dad_detect(G["dad"], im, KP_LO)[0][0],
        "aliked origin=corner (expect 0)": lambda im: G[f"aliked{KP_LO}"].extract(to_image_tensor(im))["keypoints"][0],
        "aliked origin=center, control (expect -1)": lambda im: centre.extract(to_image_tensor(im))["keypoints"][0],
    }
    det_res = {k: [] for k in detectors}
    flow = {"identity (expect 0)": [], "rotated180 (expect 0 for corner, -1 for centre)": []}
    for rel in rels:
        rgb = read_rgb(G["train"] / rel)
        big = cv2.resize(rgb, (1024, 768), interpolation=cv2.INTER_AREA)  # no further resize inside the detectors
        rot = np.ascontiguousarray(big[::-1, ::-1])
        wh = torch.tensor([1024.0, 768.0], device=DEV)
        for name, fn in detectors.items():
            ka, kb = fn(big), fn(rot)
            mapped = wh - ka
            dist = torch.cdist(mapped.float(), kb.float(), compute_mode="donot_use_mm_for_euclid_dist")
            nn1, nn0 = dist.argmin(1), dist.argmin(0)
            idx = torch.arange(len(mapped), device=nn1.device)
            keep = (nn0[nn1] == idx) & (dist[idx, nn1] < 2.0)
            det_res[name].append((kb[nn1[keep]] - mapped[keep]).cpu())
        small = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)  # the descriptor input size
        queries = dad_detect(G["dad"], big, KP_LO)[0] * torch.tensor([512 / 1024, 512 / 768], device=DEV)
        da = describe(matcher, small)
        for name, image in [("identity (expect 0)", small),
                            ("rotated180 (expect 0 for corner, -1 for centre)", np.ascontiguousarray(small[::-1, ::-1]))]:
            pred = matcher.match({**da, "keypoints": queries}, describe(matcher, image))
            target = queries if name.startswith("identity") else 512.0 - queries
            keep = pred["valid0"][0] & (pred["confidence0"][0] > 0.5)
            res = pred["p2d0_i1"][0] - target[0]
            flow[name].append(res[keep & (res.abs().amax(-1) < 4)].cpu())

    def describe_residuals(chunks):
        v = torch.cat(chunks).numpy() if chunks else np.zeros((0, 2))
        if not len(v):
            return {"points": 0}
        return {"points": len(v), "median_x": round(float(np.median(v[:, 0])), 3),
                "median_y": round(float(np.median(v[:, 1])), 3),
                "iqr_x": round(float(np.subtract(*np.percentile(v[:, 0], [75, 25]))), 3),
                "iqr_y": round(float(np.subtract(*np.percentile(v[:, 1], [75, 25]))), 3)}

    out = {"images": rels, "detectors_residual_px_at_1024x768": {k: describe_residuals(v) for k, v in det_res.items()},
           "flexglue_residual_px_at_512x512": {k: describe_residuals(v) for k, v in flow.items()}}
    log(json.dumps(out, indent=1))
    return out


def sec_perf():
    matcher = G["matcher"]
    out = {"warmup_discarded": WARMUP, "note": "milliseconds; GPU synchronised around every timer"}
    pairs = G.get("pairs") or select_pairs()
    same = [p for p in pairs if p["category"] == "same_scene"]
    non = [p for p in pairs if p["category"] in ("cross_within_folder", "cross_dataset", "outlier")]
    half = 3 if LOCAL else 24
    same = same[::max(1, len(same) // half)][:half]
    non = non[::max(1, len(non) // half)][:half]
    used = set(G.get("store", {}))
    fresh = [r["rel"] for r in load_labels() if r["rel"] not in used and (G["train"] / r["rel"]).is_file()]
    n_images = 4 if LOCAL else 40
    fresh = [fresh[i] for i in np.random.default_rng(1).choice(len(fresh), min(n_images + WARMUP, len(fresh)),
                                                               replace=False)]

    # image decode, first read from the mount and then from the page cache
    cold = [timed(lambda p=r: read_rgb(G["train"] / p))[1] for r in fresh]
    images = [read_rgb(G["train"] / r) for r in fresh]
    warm = [timed(lambda p=r: read_rgb(G["train"] / p))[1] for r in fresh]
    sizes = [im.shape[0] * im.shape[1] / 1e6 for im in images]
    out["decode_ms"] = {"first_read": stats(cold), "cached_read": stats(warm),
                        "megapixels_median": round(float(np.median(sizes)), 2),
                        "megapixels_max": round(float(max(sizes)), 2)}
    log(f"decode: {out['decode_ms']}")

    # detection: preprocessing (including host to device), then inference and keypoints back to host
    out["detect_ms"] = {}
    for n in (KP_LO, KP_HI):
        for det in ("dad", "aliked"):
            for rgb in images[:WARMUP]:
                dad_detect(G["dad"], rgb, n) if det == "dad" else G[f"aliked{n}"].extract(to_image_tensor(rgb))
            base = mem_reset()
            prep, infer, total = [], [], []
            for rgb in images:
                if det == "dad":
                    t, a = timed(lambda: dad_prepare(G["dad"], rgb))
                    _, b = timed(lambda: dad_infer(G["dad"], t, rgb, n)[0].cpu())
                else:  # ALIKED resizes on the device inside extract()
                    t, a = timed(lambda: to_image_tensor(rgb))
                    _, b = timed(lambda: G[f"aliked{n}"].extract(t)["keypoints"].cpu())
                prep.append(a)
                infer.append(b)
                total.append(a + b)
            key = f"{det}_{n}"
            out["detect_ms"][key] = {"total": stats(total, WARMUP), "prepare_and_upload": stats(prep, WARMUP),
                                     "inference_and_download": stats(infer, WARMUP), "memory": mem_peak(base)}
            log(f"detect {key}: {out['detect_ms'][key]}")

    # FlexGlue per-image descriptors
    for rgb in images[:WARMUP]:
        describe(matcher, rgb)
    base = mem_reset()
    upload, forward, download, total = [], [], [], []
    size = matcher.conf.describe_resize
    for rgb in images:
        t, a = timed(lambda: to_image_tensor(rgb))
        d, b = timed(lambda: matcher.descriptor.describe(t, resize=size))
        h, c = timed(lambda: d["features"].cpu())
        upload.append(a)
        forward.append(b)
        download.append(c)
        total.append(a + b + c)
    out["describe_ms"] = {"total": stats(total, WARMUP), "upload": stats(upload, WARMUP),
                          "forward": stats(forward, WARMUP), "download": stats(download, WARMUP),
                          "map_bytes_fp32": h.numel() * h.element_size(), "memory": mem_peak(base)}
    out["describe_batched"] = {}
    for bs in (2, 4, 8):
        try:
            batches = [images[i:i + bs] for i in range(0, len(images) - bs + 1, bs)]
            if not batches:
                continue
            matcher.descriptor.describe([to_image_tensor(im) for im in batches[0]], resize=size)
            base = mem_reset()
            ms = [timed(lambda: matcher.descriptor.describe(
                [to_image_tensor(im) for im in x], resize=size)["features"].cpu())[1] / bs for x in batches]
            out["describe_batched"][bs] = {"per_image": stats(ms), "memory": mem_peak(base)}
        except torch.cuda.OutOfMemoryError as e:
            out["describe_batched"][bs] = f"out of memory: {str(e)[:120]}"
            break
    log(f"describe: {out['describe_ms']}\nbatched: {out['describe_batched']}")

    # matching
    plist = [{**p, "covisible": True} for p in same] + [{**p, "covisible": False} for p in non]
    order = np.random.default_rng(2).permutation(len(plist))
    plist = [plist[i] for i in order]
    out["match_pairs"] = {"covisible_same_scene": len(same), "not_covisible": len(non)}
    es_settings = {"early_stop_off": {},
                   "es_cov0.8_decay0.2_readme": {"min_covisibility": 0.8, "early_stop_decay": 0.2},
                   "es_cov0.8_decay0.5_onnx": {"min_covisibility": 0.8, "early_stop_decay": 0.5},
                   "es_cov0.9_decay0.1_paper_reading": {"min_covisibility": 0.9, "early_stop_decay": 0.1}}
    for n in (KP_LO, KP_HI):
        res = {}
        host = [(inputs(p["a"], n, "cpu"), inputs(p["b"], n, "cpu")) for p in plist]
        gpu = [(to_device(a, DEV), to_device(b, DEV)) for a, b in host]
        flags = np.array([p["covisible"] for p in plist])

        def measure(name, call, source, extra=None):
            for a, b in source[:WARMUP]:
                call(a, b)
            base = mem_reset()
            ms, info = [], []
            for a, b in source:
                value, t = timed(lambda: call(a, b))
                ms.append(t)
                info.append(value)
            ms = np.array(ms)
            row = {"all": stats(list(ms)), "covisible": stats(list(ms[flags])),
                   "not_covisible": stats(list(ms[~flags])), "memory": mem_peak(base)}
            if extra:
                row.update(extra(info))
            res[name] = row
            log(f"match kp{n} {name}: median {row['all'].get('median')} ms "
                f"(covisible {row['covisible'].get('median')}, not {row['not_covisible'].get('median')})")
            return info

        def run_host(conf):
            def call(a, b):
                p = matcher.match(to_device(a, DEV), to_device(b, DEV), sparse=True, **conf)
                m, s, c = result_to_host(p)
                return {"stop_layer": p["stop_layer"], "covis": float(c[0]), "matches": int((m > -1).sum())}
            return call

        full = None
        for name, conf in es_settings.items():
            def extra(info, conf=conf):
                layers = [i["stop_layer"] for i in info]
                row = {"stop_layer_counts": {int(k): layers.count(k) for k in sorted(set(layers))},
                       "stopped_early_share_covisible": float(np.mean([l < 9 for l, f in zip(layers, flags) if f])),
                       "stopped_early_share_not_covisible": float(np.mean([l < 9 for l, f in zip(layers, flags) if not f]))}
                if conf:
                    t = conf["min_covisibility"]
                    row["rejected_early_but_full_run_passes"] = int(sum(
                        i["stop_layer"] < 9 and f_["covis"] >= t for i, f_ in zip(info, full)))
                    row["full_run_pairs_passing_threshold"] = int(sum(f_["covis"] >= t for f_ in full))
                return row

            info = measure(f"host_cached/{name}", run_host(conf), host, extra)
            if not conf:
                full = info

        measure("gpu_resident/early_stop_off",
                lambda a, b: result_to_host(matcher.match(a, b, sparse=True)), gpu)
        measure("gpu_resident/fp32_transformer",
                lambda a, b: result_to_host(matcher.match(a, b, sparse=True, mp=None)), gpu)
        no_kp = [(a, {k: v for k, v in b.items() if k != "keypoints"}) for a, b in gpu]

        def one_way(conf):
            def call(a, b):
                p = matcher.match(a, b, **conf)
                return (p["matches0"].cpu(), p["matching_scores0"].cpu(), p["p2d0_i1"].cpu())
            return call

        measure("gpu_resident/one_direction_with_cycle_check", one_way({}), no_kp)
        measure("gpu_resident/one_direction_no_cycle_check", one_way({"max_distance_px": None}), no_kp)
        measure("gpu_resident/both_directions_non_sparse_default", one_way({}), gpu)
        out[f"match_kp{n}"] = res  # keep these timings even if a later sub-block fails
        R["perf"] = out
        save()

        # split of the sparse match, using the same methods match() calls
        try:
            parts = {"decode_pair": [], "correspondence_heads": [], "mutual_nn": []}
            identical = []
            for k, (a, b) in enumerate(gpu[:WARMUP] + gpu):
                conf = matcher.resolve_conf({})
                x, y = matcher.describe_inputs(a, b, conf)
                context, t1 = timed(lambda: matcher.decode_pair(x, y, conf))
                pred, t2 = timed(lambda: matcher.keypoint_correspondences(context, x, y, [(0, 1), (1, 0)], conf,
                                                                          cycle=False))
                nn_, t3 = timed(lambda: matcher.sparse_matches(pred, x, y, conf))
                if k >= WARMUP:
                    for key, t in zip(parts, (t1, t2, t3)):
                        parts[key].append(t)
                    if k < WARMUP + 5:
                        identical.append(bool((nn_["matches0"] == matcher.match(a, b, sparse=True)["matches0"]).all()))
            res["split_ms"] = {key: stats(v) for key, v in parts.items()}
            res["split_ms"]["equals_match_output"] = all(identical)
            log(f"match kp{n} split: {res['split_ms']}")
        except Exception:  # noqa: BLE001
            res["split_error"] = {"error": traceback.format_exc()[-1500:]}
            log(f"match kp{n} split_error failed: {res['split_error']}")

        # batched: equal keypoint counts, features and keypoints from the host cache
        try:
            res["batched"] = {}
            single = [matcher.match(a, b, sparse=True)["matches0"].cpu() for a, b in gpu[:8]]
            for bs in ((1, 2, 4) if LOCAL else (1, 2, 4, 8, 16)):
                try:
                    groups = [host[i:i + bs] for i in range(0, len(host) - bs + 1, bs)]
                    if not groups:
                        continue
                    batches = [tuple({k: torch.cat([g[s][k] for g in group]) for k in group[0][s]} for s in (0, 1))
                               for group in groups]

                    def call(batch):
                        p = matcher.match(to_device(batch[0], DEV), to_device(batch[1], DEV), sparse=True)
                        return result_to_host(p)

                    first = call(batches[0])[0]
                    call(batches[0])
                    base = mem_reset()
                    ms = [timed(lambda: call(x))[1] / bs for x in batches]
                    agree = [float((first[i] == single[i][0]).float().mean()) for i in range(min(bs, len(single)))]
                    res["batched"][bs] = {"per_pair": stats(ms), "pairs_per_s": round(1000 / float(np.mean(ms)), 2),
                                          "memory": mem_peak(base), "min_agreement_with_single": min(agree)}
                    log(f"match kp{n} batch {bs}: {res['batched'][bs]}")
                    del batches
                except torch.cuda.OutOfMemoryError as e:
                    res["batched"][bs] = f"out of memory: {str(e)[:120]}"
                    log(f"match kp{n} batch {bs}: out of memory")
                    break
        except Exception:  # noqa: BLE001
            res["batched_error"] = {"error": traceback.format_exc()[-1500:]}
            log(f"match kp{n} batched_error failed: {res['batched_error']}")

        out[f"match_kp{n}"] = res
        del gpu
        save()
        R["perf"] = out  # keep partial results if a later budget fails
    return out


WORKER_MAIN = r'''
cv2.setNumThreads(2)
torch.set_num_threads(2)
cfg = json.loads(Path(sys.argv[1]).read_text())
rank = int(sys.argv[2])
barrier = Path(cfg["barrier"])
FlexGlue = import_module("flexglue").FlexGlue
matcher = FlexGlue(weights=cfg["weights"], mp="float16", **cfg["flexglue_kw"]).eval().to(DEV)
dad_model = import_module("dad").load_DaD()
dad_model.eval()
if cfg["local"]:
    shrink_for_cpu(dad_model)
images = cfg["images"][rank]
report = {"rank": rank, "device_count_visible": torch.cuda.device_count()}


def wait(phase):
    (barrier / f"ready_{phase}_{rank}").touch()
    deadline = time.time() + 600
    while not (barrier / f"go_{phase}").exists():
        if time.time() > deadline:
            raise TimeoutError(f"barrier {phase}")
        time.sleep(0.05)


def run(phase, items, fn, warm):
    for item in items[:warm]:
        fn(item)
    sync()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    wait(phase)
    start = time.time()
    results = [fn(item) for item in items]
    sync()
    end = time.time()
    report[phase] = {"count": len(items), "start": start, "end": end, "per_s": len(items) / (end - start)}
    if torch.cuda.is_available():
        report[phase]["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return results


with torch.inference_mode():
    def extract(path):
        rgb = read_rgb(path)
        kp = dad_detect(dad_model, rgb, cfg["kp_hi"])[0].cpu()
        return {**to_device(describe(matcher, rgb), "cpu"), "keypoints": kp}

    cache = run("extract", images, extract, cfg["warmup"])
    n = len(cache)
    index = [(i % n, (i % n + 1 + i // n) % n) for i in range(cfg["pairs_lo"])]

    def matcher_phase(name, budget, count):
        def one(pair):
            a, b = ({**cache[i], "keypoints": cache[i]["keypoints"][:, :budget]} for i in pair)
            result_to_host(matcher.match(to_device(a, DEV), to_device(b, DEV), sparse=True))
        run(name, index[:count], one, cfg["warmup"])

    matcher_phase("match_lo", cfg["kp_lo"], cfg["pairs_lo"])
    matcher_phase("match_hi", cfg["kp_hi"], cfg["pairs_hi"])
(barrier / f"report_{rank}.json").write_text(json.dumps(report))
'''


def sec_two_gpu():
    gpus = torch.cuda.device_count() if DEV == "cuda" else (2 if LOCAL else 0)
    assert gpus >= 2, f"two GPUs needed, found {gpus}"
    for key in [k for k in G if k == "matcher" or k == "dad" or k.startswith("aliked") or k == "store"]:
        del G[key]  # free this process's GPU memory before starting the workers
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    n_images, pairs_lo, pairs_hi = (4, 6, 4) if LOCAL else (60, 200, 80)
    rels = [r["rel"] for r in load_labels() if (G["train"] / r["rel"]).is_file()]
    pick = np.random.default_rng(3).choice(len(rels), 2 * n_images, replace=False)
    paths = [str(G["train"] / rels[i]) for i in pick]
    for p in paths:  # warm the page cache so that the solo and paired runs read under the same conditions
        Path(p).read_bytes()
    root = Path(tempfile.mkdtemp(prefix="m3two_"))
    script = root / "worker.py"
    script.write_text("import json, sys, time\nfrom importlib import import_module\nfrom pathlib import Path\n"
                      "import cv2\nimport numpy as np\nimport torch\nfrom PIL import Image\n"
                      "DEV = 'cuda' if torch.cuda.is_available() else 'cpu'\n" + HELPERS + WORKER_MAIN, encoding="utf-8")
    phases = ["extract", "match_lo", "match_hi"]

    def launch(label, ranks, limit):
        barrier = root / label
        barrier.mkdir()
        cfg = {"weights": str(G["weights"]), "flexglue_kw": FLEXGLUE_KW, "local": LOCAL, "barrier": str(barrier), "images": [paths[:n_images], paths[n_images:]],
               "kp_lo": KP_LO, "kp_hi": KP_HI, "pairs_lo": pairs_lo, "pairs_hi": pairs_hi, "warmup": WARMUP}
        (barrier / "cfg.json").write_text(json.dumps(cfg))
        procs, logs = [], []
        for rank in ranks:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(rank), "OMP_NUM_THREADS": "2"}
            logfile = open(barrier / f"worker_{rank}.log", "w")
            logs.append(logfile)
            procs.append(subprocess.Popen([sys.executable, str(script), str(barrier / "cfg.json"), str(rank)],
                                          env=env, stdout=logfile, stderr=subprocess.STDOUT))
        try:
            deadline = time.time() + limit
            for phase in phases:
                while not all((barrier / f"ready_{phase}_{r}").exists() for r in ranks):
                    if any(p.poll() not in (None, 0) for p in procs) or time.time() > deadline:
                        raise RuntimeError(f"a worker failed or timed out before {phase}")
                    time.sleep(0.05)
                (barrier / f"go_{phase}").touch()
            for p in procs:
                assert p.wait(timeout=max(1, deadline - time.time())) == 0, "worker exit code"
        except Exception:
            for rank in ranks:
                log(f"worker {rank} log:\n{(barrier / f'worker_{rank}.log').read_text()[-4000:]}")
            raise
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            for f in logs:
                f.close()
        return [json.loads((barrier / f"report_{r}.json").read_text()) for r in ranks]

    # the whole section must end before DEADLINE_S, or cache_check (the offline proof) is lost
    left = DEADLINE_S - (time.time() - START) - 120
    assert left > 120, f"only {left:.0f}s left for two_gpu"
    solo = launch("solo", [0], left * 0.4)
    both = launch("pair", [0, 1], DEADLINE_S - (time.time() - START) - 90)
    out = {"images_per_worker": n_images, "pairs_lo": pairs_lo, "pairs_hi": pairs_hi, "cpu_threads_per_worker": 2,
           "kp_budgets": [KP_LO, KP_HI], "solo": solo, "pair": both, "summary": {}}
    for phase in phases:
        rate_solo = solo[0][phase]["per_s"]
        count = sum(w[phase]["count"] for w in both)
        wall = max(w[phase]["end"] for w in both) - min(w[phase]["start"] for w in both)
        out["summary"][phase] = {"solo_per_s": round(rate_solo, 3), "two_process_per_s": round(count / wall, 3),
                                 "speedup": round(count / wall / rate_solo, 3),
                                 "per_worker_per_s": [round(w[phase]["per_s"], 3) for w in both]}
    log(json.dumps(out["summary"], indent=1))
    return out


def sec_cache_check():
    after = cache_listing()
    new = sorted(set(after) - set(G["cache_before"]))
    out = {"files_before": len(G["cache_before"]), "files_after": len(after), "new_files": new,
           "hf_cache_files": [k for k in after if k.startswith("hf/")]}
    log(json.dumps(out))
    assert not new, f"files appeared in the cache during an offline run: {new}"
    return out


run_section("env", sec_env, min_seconds=0)
run_section("mounts", sec_mounts, min_seconds=0)
run_section("install", sec_install, needs=["mounts"])
run_section("cache", sec_cache, needs=["install"])
run_section("load", sec_load, needs=["cache"])
run_section("weights_hash", sec_weights_hash, needs=["mounts"])
run_section("source_audit", sec_source_audit, needs=["install"])
run_section("correctness", sec_correctness, needs=["load"], min_seconds=420)
run_section("api_checks", sec_api_checks, needs=["load"], min_seconds=240)
run_section("coords", sec_coords, needs=["load"], min_seconds=120)
run_section("perf", sec_perf, needs=["load"], min_seconds=480)
run_section("two_gpu", sec_two_gpu, needs=["load"], min_seconds=420)
run_section("cache_check", sec_cache_check, needs=["cache"], min_seconds=0)

R["total_seconds"] = round(time.time() - START, 1)
save()
log("SUMMARY")
for name, s in R["sections"].items():
    log(f"  {name}: {s['status']} ({s.get('seconds', '-')}s)")
log(f"failed or skipped: {R['failed_sections'] or 'none'}")
log("M3 SMOKE DONE")
