"""Build the M9 copy of the 1st-place ns64 notebook: path/compat changes only.

Usage: python scripts/build_m9_ns64.py [--out build/m9/kernel]
Never pushes anything; prints the push command at the end.
"""
import argparse
import copy
import difflib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIG_NB = ROOT / "notebooks" / "m9_ns64_original.ipynb"
ORIG_META = ROOT / "build" / "m9" / "ref" / "original-kernel-metadata.json"

PREFLIGHT_SRC = r'''# M9 preflight + path resolver (pure Python)
import json, os, platform, sys, time

M9_T0 = time.time()
os.environ["M9_T0"] = repr(M9_T0)

print("python", sys.version)
print("platform", platform.platform())
try:
    import torch
    print("torch", torch.__version__, "cuda devices", torch.cuda.device_count())
except Exception as e:
    print("torch import failed:", repr(e))

# M9_SKIP_PYCHECK is TEST-ONLY (local pytest runs on Python 3.13). Never set on Kaggle.
if os.environ.get("M9_SKIP_PYCHECK") != "1":
    assert sys.version_info[:2] == (3, 11), (
        "M9: expected Python 3.11 but got %d.%d. The docker_image pin did not take, "
        "so the cp311 wheels cannot install." % sys.version_info[:2])
    import torch
    assert torch.cuda.device_count() == 2, (
        "M9: expected 2 GPUs (T4 x2) but got %d; torchrun --nproc_per_node 2 needs both." % torch.cuda.device_count())

INPUT = os.environ.get("M9_INPUT", "/kaggle/input")
M9_WORK = os.environ.get("M9_WORK", "/kaggle/working")
os.makedirs(M9_WORK, exist_ok=True)


def _fwd(p):
    return p.replace("\\", "/")


def _walk(base, max_depth):
    base = os.path.normpath(base)
    for dp, dns, fns in os.walk(base):
        depth = 0 if os.path.normpath(dp) == base else os.path.relpath(dp, base).count(os.sep) + 1
        if depth >= max_depth:
            dns[:] = []
        yield dp, dns, fns


def _find_comp():
    for c in (INPUT + "/competitions/image-matching-challenge-2025-ongoing",
              INPUT + "/image-matching-challenge-2025-ongoing"):
        if os.path.isfile(c + "/sample_submission.csv") and os.path.isdir(c + "/test"):
            return c
    for dp, dns, fns in _walk(INPUT, 3):
        if "sample_submission.csv" in fns and "test" in dns:
            return dp
    raise RuntimeError("M9: competition root not found under %s (need sample_submission.csv and test/)" % INPUT)


def _find_dataset(slug, marker):
    for c in (INPUT + "/datasets/ns6464/" + slug, INPUT + "/" + slug):
        if os.path.exists(c + "/" + marker):
            return c
    for dp, dns, fns in _walk(INPUT, 4):
        if os.path.basename(dp) == slug and os.path.exists(os.path.join(dp, marker)):
            return dp
    raise RuntimeError("M9: dataset '%s' not found under %s (marker %s)" % (slug, INPUT, marker))


def _find_model(model, variation, owner, marker):
    for fw in ("pytorch", "PyTorch"):
        for c in (INPUT + "/models/%s/%s/%s/%s/1" % (owner, model, fw, variation),
                  INPUT + "/%s/%s/%s/1" % (model, fw, variation)):
            if marker is None:
                if os.path.isdir(c) and os.listdir(c):
                    print("M9 %s listing:" % model, sorted(os.listdir(c)))
                    return c
            elif os.path.isfile(c + "/" + marker):
                return c
    for dp, dns, fns in _walk(INPUT, 7):
        if marker is not None:
            _l = _fwd(dp).lower()
            if marker in fns and ("/%s/" % model) in _l and ("/%s/" % variation.lower()) in _l:
                return dp
        elif (_fwd(dp).lower().endswith("dinov2/pytorch/%s/1" % variation) and os.listdir(dp)):
            print("M9 %s listing:" % model, sorted(os.listdir(dp)))
            return dp
    raise RuntimeError("M9: model '%s/%s' not found under %s" % (model, variation, INPUT))


M9_COMP = _fwd(_find_comp())
M9_GLOMAP = _fwd(_find_dataset("glomap", "glomap_build/glomap"))
M9_M23 = _fwd(_find_dataset("imc2023models", "research_only/magicleap/superpoint_v1.pth"))
M9_M25 = _fwd(_find_dataset("imc2025models", "mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"))
M9_LIB = _fwd(_find_dataset("ns64-imc2025lib", "models.yaml"))
M9_DINOV2 = _fwd(_find_model("dinov2", "base", "metaresearch", None))
M9_ALIKED = _fwd(_find_model("aliked", "aliked-n16", "oldufo", "aliked-n16.pth"))
M9_LIGHTGLUE = _fwd(_find_model("lightglue", "aliked", "oldufo", "aliked_lightglue.pth"))

_ROOTS = dict(M9_COMP=M9_COMP, M9_GLOMAP=M9_GLOMAP, M9_M23=M9_M23, M9_M25=M9_M25,
              M9_LIB=M9_LIB, M9_DINOV2=M9_DINOV2, M9_ALIKED=M9_ALIKED, M9_LIGHTGLUE=M9_LIGHTGLUE)
for _k, _v in _ROOTS.items():
    globals()[_k] = _v
    os.environ[_k] = _v

# models.yaml: plain text prefix substitution only
import yaml
with open(M9_LIB + "/models.yaml", "r", encoding="utf-8", newline="") as fp:
    _txt = fp.read()
for _old, _new in (("../input/imc2023models", M9_M23), ("../input/imc2025models", M9_M25),
                   ("/kaggle/input/imc2023models", M9_M23), ("/kaggle/input/imc2025models", M9_M25),
                   ("/kaggle/input/dinov2/pytorch/base/1", M9_DINOV2),
                   ("/kaggle/input/aliked/pytorch/aliked-n16/1", M9_ALIKED),
                   ("/kaggle/input/lightglue/pytorch/aliked/1", M9_LIGHTGLUE)):
    _txt = _txt.replace(_old, _new)
M9_MODELS_YAML = M9_WORK + "/m9_models.yaml"
with open(M9_MODELS_YAML, "w", encoding="utf-8", newline="") as fp:
    fp.write(_txt)

_models = yaml.safe_load(_txt)
_lg = [k for k, v in _models.items()
       if isinstance(v, dict) and str(v.get("kernel", "")).endswith("aliked_lightglue.pth")]
assert _lg, "M9: no models.yaml key has a kernel path ending with aliked_lightglue.pth"
_keys = ["MAST3R", "MAST3R_RETRIEVAL", "MAST3R_RETRIEVAL_CODEBOOK", "ISC", "DINOV2_BASE",
         "ALIKED_LIGHTGLUE_N16", "MAGICLEAP_SUPERPOINT"] + _lg
for _k in _keys:
    assert _k in _models, "M9: key %s missing from models.yaml" % _k
    _p = _models[_k]["kernel"]
    print("%-28s %s" % (_k, _p))
    assert os.path.exists(_p), "M9: kernel path for %s does not exist: %s" % (_k, _p)

print("M9 roots:")
for _k, _v in _ROOTS.items():
    print("  %-13s %s" % (_k, _v))

with open(M9_WORK + "/m9_paths.json", "w") as fp:
    json.dump(dict(_ROOTS, python=sys.version, rerun=bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN")),
                   models_yaml=M9_MODELS_YAML), fp, indent=2)
'''

REPORT_SRC = r'''# M9 report (pure Python, never raises)
import csv, json, os, sys, time
_work = os.environ.get("M9_WORK", "/kaggle/working")
_rep = {"python": sys.version, "rerun": bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))}
try:
    _rep["elapsed_s"] = time.time() - float(os.environ["M9_T0"])
except Exception as e:
    _rep["elapsed_s"] = None
try:
    _rep["paths"] = json.load(open(os.path.join(_work, "m9_paths.json")))
except Exception as e:
    _rep["paths"] = "unavailable: %r" % (e,)
try:
    _sub = "submission.csv"
    _rep["submission_exists"] = os.path.exists(_sub)
    if _rep["submission_exists"]:
        with open(_sub, newline="") as fp:
            _rows = list(csv.reader(fp))
        _rep["rows"] = max(len(_rows) - 1, 0)
        _rep["columns"] = len(_rows[0]) if _rows else 0
        _comp = _rep["paths"]["M9_COMP"]
        with open(os.path.join(_comp, "sample_submission.csv"), newline="") as fp:
            _hdr = next(csv.reader(fp))
        _rep["header_ok"] = bool(_rows) and _rows[0] == _hdr
except Exception as e:
    _rep["error"] = repr(e)
try:
    with open(os.path.join(_work, "m9_report.json"), "w") as fp:
        json.dump(_rep, fp, indent=2)
except Exception as e:
    print("M9 report write failed", repr(e))
print(json.dumps(_rep, indent=2, default=str))
'''

OLD_PATHS = ["/kaggle/input/glomap", "/kaggle/input/ns64-imc2025lib", "/kaggle/input/imc2023models",
             "/kaggle/input/imc2025models", "/kaggle/input/image-matching-challenge-2025"]


def src(cell):
    s = cell["source"]
    return s if isinstance(s, str) else "".join(s)


def lines(s):
    return s.splitlines(keepends=True)


def rep(text, old, new, label):
    assert text.count(old) > 0, "no match for %r in %s" % (old, label)
    return text.replace(old, new)


def new_cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines(source)}


def transform(orig_cells):
    """Return new sources for the original cells (same indices)."""
    s = [src(c) for c in orig_cells]
    n = list(s)
    n[1] = rep(s[1], "/kaggle/input/glomap", "$M9_GLOMAP", "cell1")
    for i in (2, 3, 4):
        n[i] = rep(s[i], "/kaggle/input/ns64-imc2025lib", "$M9_LIB", "cell%d" % i)
    n[5] = rep(rep(s[5], "/kaggle/input/imc2023models", "$M9_M23", "cell5"),
               "/kaggle/input/imc2025models", "$M9_M25", "cell5")
    n[6] = rep(s[6], "os.environ['DEFAULT_DATASET_DIR'] = '/kaggle/input/image-matching-challenge-2025'",
               "os.environ['DEFAULT_DATASET_DIR'] = M9_COMP", "cell6")
    n[6] = rep(n[6], "os.environ['DEFAULT_MODEL_LIST_PATH'] = '/kaggle/input/ns64-imc2025lib/models.yaml'",
               "os.environ['DEFAULT_MODEL_LIST_PATH'] = os.path.join(os.environ.get('M9_WORK', '/kaggle/working'), 'm9_models.yaml')",
               "cell6")
    # the commented-out '#os.environ[...imc2023models/models.yaml]' line in cell 6 is left unchanged
    n[6] = n[6].replace("#os.environ['DEFAULT_MODEL_LIST_PATH'] = '/kaggle/input/imc2023models/models.yaml'",
                        "#os.environ['DEFAULT_MODEL_LIST_PATH'] = '/kaggle/input/imc2023models/models.yaml'")
    n[10] = rep(rep(s[10], "DEFAULT_DATASET_DIR=/kaggle/input/image-matching-challenge-2025",
                    "DEFAULT_DATASET_DIR=$M9_COMP", "cell10"),
                "DEFAULT_MODEL_LIST_PATH=/kaggle/input/ns64-imc2025lib/models.yaml",
                "DEFAULT_MODEL_LIST_PATH=/kaggle/working/m9_models.yaml", "cell10")
    return n


def self_check(orig_cells, new_cells):
    o = [src(c) for c in orig_cells]
    nw = [src(c) for c in new_cells]
    assert len(nw) == len(o) + 2
    for i, t in enumerate(nw):
        if i == 0:
            continue
        for p in OLD_PATHS:
            if i == 7 and p == "/kaggle/input/imc2023models" and t.count(p) == 1 and "#os.environ" in t:
                continue  # the untouched commented-out line in (new) cell 7
            assert p not in t, "old path %s remains in new cell %d" % (p, i)
    assert nw[10] == o[9], "config cell changed"
    assert nw[8] == o[7] and "torch.use_deterministic_algorithms(True)" in nw[8], "determinism cell changed"
    torchrun = ("--nnodes 1 --nproc_per_node 2 --standalone -m ns64_imc2025lib.kernel "
                "-c config.yaml --env-name kernel --dist --kaggle-submit")
    assert torchrun in o[10] and torchrun in nw[11], "torchrun args changed"


def build(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    nb = json.loads(ORIG_NB.read_text(encoding="utf-8"))
    ocells = nb["cells"]
    assert len(ocells) == 14
    new_src = transform(ocells)
    cells = [new_cell(PREFLIGHT_SRC)]
    for c, t in zip(ocells, new_src):
        d = copy.deepcopy(c)
        d["source"] = lines(t)
        d["outputs"] = []
        d["execution_count"] = None
        cells.append(d)
    cells.append(new_cell(REPORT_SRC))
    self_check(ocells, cells)
    nb["cells"] = cells
    (out / "m9-ns64.ipynb").write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")

    om = json.loads(ORIG_META.read_text(encoding="utf-8"))
    meta = {
        "id": "k230076murtazajafri/imc-m9-ns64", "title": "imc m9 ns64", "code_file": "m9-ns64.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": False, "keywords": [],
        "dataset_sources": om["dataset_sources"], "kernel_sources": [],
        "competition_sources": ["image-matching-challenge-2025-ongoing"],
        "model_sources": om["model_sources"], "docker_image": om["docker_image"],
        "docker_image_pinning_type": "original", "machine_shape": om["machine_shape"],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    md = ["# M9 changes (auto-generated by scripts/build_m9_ns64.py)", "",
          "Original cell i is new cell i+1 (new notebook has 16 cells).", "",
          "## Inserted cell 0: M9 preflight + path resolver", "```python", PREFLIGHT_SRC.rstrip(), "```", ""]
    for i, (a, b) in enumerate(zip([src(c) for c in ocells], new_src)):
        if a != b:
            d = "".join(difflib.unified_diff(lines(a), lines(b), "original cell %d" % i, "new cell %d" % (i + 1), n=1))
            md += ["## Changed original cell %d (new index %d)" % (i, i + 1), "```diff", d.rstrip(), "```", ""]
    md += ["Note: the commented-out `#os.environ['DEFAULT_MODEL_LIST_PATH'] = '/kaggle/input/imc2023models/models.yaml'` "
           "line in original cell 6 was LEFT UNCHANGED (it is a comment).", "",
           "## Appended cell 15: M9 report", "```python", REPORT_SRC.rstrip(), "```", "",
           "## Metadata diff (original -> new)", "```"]
    for k in sorted(set(om) | set(meta)):
        a, b = om.get(k, "<absent>"), meta.get(k, "<absent>")
        md.append("%s: %s" % (k, "unchanged %s" % json.dumps(a) if a == b else "%s -> %s" % (json.dumps(a), json.dumps(b))))
    md += ["```", "", "## Push command (NOT run by the builder)", "```", "kaggle kernels push -p build/m9/kernel", "```", ""]
    (out.parent / "CHANGES.md").write_text("\n".join(md), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "m9" / "kernel"))
    a = ap.parse_args()
    o = build(a.out)
    print("built", o, "; changes:", Path(o).parent / "CHANGES.md")
    print("push command (not run): kaggle kernels push -p build/m9/kernel")
