import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_m9_ns64", ROOT / "scripts" / "build_m9_ns64.py")
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)

ORIG = json.loads((ROOT / "notebooks" / "m9_ns64_original.ipynb").read_text(encoding="utf-8"))
ORIG_META = json.loads((ROOT / "build" / "m9" / "ref" / "original-kernel-metadata.json").read_text(encoding="utf-8"))
MODELS_YAML = ROOT / "build" / "m9" / "ref" / "ns64_models.yaml"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("m9") / "kernel"
    b.build(out)
    nb = json.loads((out / "m9-ns64.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
    return out, nb, meta


def S(c):
    return b.src(c)


def test_outputs_and_metadata(built):
    out, nb, meta = built
    assert (out.parent / "CHANGES.md").exists()
    assert len(nb["cells"]) == 16
    assert nb["nbformat"] == ORIG["nbformat"] and nb["nbformat_minor"] == ORIG["nbformat_minor"]
    assert all(c.get("outputs", []) == [] for c in nb["cells"])
    assert meta["is_private"] is True and meta["enable_internet"] is False
    assert meta["competition_sources"] == ["image-matching-challenge-2025-ongoing"]
    assert meta["docker_image"] == ORIG_META["docker_image"]
    assert meta["docker_image_pinning_type"] == "original"
    assert meta["dataset_sources"] == ORIG_META["dataset_sources"] and len(meta["dataset_sources"]) == 4
    assert meta["model_sources"] == ORIG_META["model_sources"] and len(meta["model_sources"]) == 3
    assert meta["code_file"] == "m9-ns64.ipynb"


def test_only_expected_cells_changed(built):
    _, nb, _ = built
    changed = {i for i, c in enumerate(ORIG["cells"]) if S(c) != S(nb["cells"][i + 1])}
    assert changed == {1, 2, 3, 4, 5, 6, 10}
    assert S(nb["cells"][10]) == S(ORIG["cells"][9])
    assert S(nb["cells"][8]) == S(ORIG["cells"][7])
    assert "M9 preflight" in S(nb["cells"][0]) and "M9 report" in S(nb["cells"][-1])


def test_no_old_paths_outside_resolver(built):
    _, nb, _ = built
    pat = re.compile(r"/kaggle/input/(glomap|ns64-imc2025lib|imc2023models|imc2025models|image-matching-challenge-2025)")
    for i, c in enumerate(nb["cells"][1:], 1):
        for line in S(c).splitlines():
            if pat.search(line):
                assert line.startswith("#"), (i, line)  # only the untouched commented-out line
    assert "$M9_COMP" in S(nb["cells"][11]) and "/kaggle/working/m9_models.yaml" in S(nb["cells"][11])


def _touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x")


def make_tree(tmp, new_layout):
    inp = tmp / "input"
    ds = (lambda s: inp / "datasets" / "ns6464" / s) if new_layout else (lambda s: inp / s)
    comp = inp / ("competitions/image-matching-challenge-2025-ongoing" if new_layout
                  else "image-matching-challenge-2025-ongoing")
    _touch(comp / "sample_submission.csv")
    (comp / "test").mkdir()
    _touch(ds("glomap") / "glomap_build" / "glomap")
    _touch(ds("imc2023models") / "research_only/magicleap/superpoint_v1.pth")
    m25 = ds("imc2025models")
    _touch(m25 / "mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")
    _touch(m25 / "mast3r_retrieval/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth")
    _touch(m25 / "mast3r_retrieval/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl")
    _touch(m25 / "isc/isc_ft_v107.pth.tar")
    lib = ds("ns64-imc2025lib")
    lib.mkdir(parents=True)
    shutil.copy(MODELS_YAML, lib / "models.yaml")
    mr = (lambda o, m, v: inp / "models" / o / m / "pytorch" / v / "1") if new_layout \
        else (lambda o, m, v: inp / m / "pytorch" / v / "1")
    _touch(mr("metaresearch", "dinov2", "base") / "config.json")
    _touch(mr("oldufo", "aliked", "aliked-n16") / "aliked-n16.pth")
    _touch(mr("oldufo", "lightglue", "aliked") / "aliked_lightglue.pth")
    return inp


def run_resolver(monkeypatch, inp, work, skip=True):
    monkeypatch.setenv("M9_INPUT", str(inp))
    monkeypatch.setenv("M9_WORK", str(work))
    if skip:
        monkeypatch.setenv("M9_SKIP_PYCHECK", "1")
    else:
        monkeypatch.delenv("M9_SKIP_PYCHECK", raising=False)
    g = {"__name__": "m9_cell"}
    exec(compile(b.PREFLIGHT_SRC, "m9_preflight", "exec"), g)
    return g


@pytest.mark.parametrize("new_layout", [True, False])
def test_resolver_layouts(tmp_path, monkeypatch, new_layout):
    inp = make_tree(tmp_path, new_layout)
    work = tmp_path / "work"
    g = run_resolver(monkeypatch, inp, work)
    f = lambda p: str(p).replace("\\", "/")
    ds = (lambda s: inp / "datasets" / "ns6464" / s) if new_layout else (lambda s: inp / s)
    assert g["M9_GLOMAP"] == f(ds("glomap"))
    assert g["M9_M23"] == f(ds("imc2023models")) and g["M9_M25"] == f(ds("imc2025models"))
    assert g["M9_LIB"] == f(ds("ns64-imc2025lib"))
    assert g["M9_COMP"].endswith("image-matching-challenge-2025-ongoing")
    assert g["M9_ALIKED"].endswith("aliked/pytorch/aliked-n16/1")
    assert g["M9_LIGHTGLUE"].endswith("lightglue/pytorch/aliked/1")
    assert g["M9_DINOV2"].endswith("dinov2/pytorch/base/1")
    assert ("/models/" in g["M9_ALIKED"]) == new_layout
    import os
    for k in ("M9_COMP", "M9_GLOMAP", "M9_M23", "M9_M25", "M9_LIB", "M9_DINOV2", "M9_ALIKED", "M9_LIGHTGLUE"):
        assert os.environ[k] == g[k]
    txt = (work / "m9_models.yaml").read_text(encoding="utf-8")
    assert "../input/imc2023models" not in txt and "../input/imc2025models" not in txt
    assert "/kaggle/input" not in txt
    m = yaml.safe_load(txt)
    for k in ("MAST3R", "MAST3R_RETRIEVAL", "MAST3R_RETRIEVAL_CODEBOOK", "ISC", "DINOV2_BASE",
              "ALIKED_LIGHTGLUE_N16", "MAGICLEAP_SUPERPOINT", "LIGHTGLUE_WITH_ALIKED_N16"):
        assert os.path.exists(m[k]["kernel"]), k
    paths = json.loads((work / "m9_paths.json").read_text())
    assert paths["M9_LIB"] == g["M9_LIB"] and "python" in paths and "rerun" in paths


def test_pycheck_fires(tmp_path, monkeypatch):
    inp = make_tree(tmp_path, True)
    with pytest.raises(AssertionError, match="docker_image pin did not take"):
        run_resolver(monkeypatch, inp, tmp_path / "work", skip=False)


def test_missing_dataset_fails_loudly(tmp_path, monkeypatch):
    inp = make_tree(tmp_path, True)
    shutil.rmtree(inp / "datasets" / "ns6464" / "imc2025models")
    with pytest.raises(RuntimeError, match="imc2025models"):
        run_resolver(monkeypatch, inp, tmp_path / "work")


def test_report_cell_without_submission(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("M9_WORK", str(tmp_path))
    exec(compile(b.REPORT_SRC, "m9_report", "exec"), {})
    rep = json.loads((tmp_path / "m9_report.json").read_text())
    assert rep["submission_exists"] is False
