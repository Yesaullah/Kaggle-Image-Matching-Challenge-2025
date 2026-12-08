import ast
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from imc import cache, m8
from imc.config import load_config
from tests.worker_stubs import make_images

ROOT = Path(__file__).resolve().parent.parent
HDR = ["image_id", "dataset", "scene", "image", "rotation_matrix", "translation_vector"]


def write_sample(path, ds_images: dict):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        for ds, names in ds_images.items():
            for n in names:
                w.writerow([f"{ds}_{n}_public", ds, "outliers", n, ";".join(["nan"] * 9), ";".join(["nan"] * 3)])


def make_comp(tmp_path, test=("A", "B"), train=("C",), extra=("D",)):
    root = tmp_path / "comp"
    names = {}
    for ds in test:
        names[ds] = make_images(root / "test" / ds, 5 if ds == "A" else 4, seed=ord(ds))
    for ds in train:
        names[ds] = make_images(root / "train" / ds, 3, seed=ord(ds))
    for ds in extra:
        names[ds] = [f"x{k}.png" for k in range(3)]
    write_sample(root / "sample_submission.csv", names)
    return root, names


def test_resolve_specs(tmp_path):
    root, names = make_comp(tmp_path)
    specs, src = m8.resolve_specs(root / "sample_submission.csv", root, allow_train=False)
    assert src == {"A": "test", "B": "test", "C": "missing", "D": "missing"}
    assert sorted(specs) == ["A", "B"] and specs["A"]["images"] == sorted(names["A"])
    assert specs["A"]["image_dir"] == str(root / "test" / "A")
    specs, src = m8.resolve_specs(root / "sample_submission.csv", root, allow_train=True)
    assert src["C"] == "train" and src["D"] == "missing" and sorted(specs) == ["A", "B", "C"]
    assert specs["C"]["image_dir"] == str(root / "train" / "C")


def test_find_competition_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        m8.find_competition_root(tmp_path)
    deep = tmp_path / "x" / "y" / "z" / "comp2"
    (deep / "test").mkdir(parents=True)
    write_sample(deep / "sample_submission.csv", {"A": ["a.png"]})
    nosib = tmp_path / "nosib"
    nosib.mkdir()
    write_sample(nosib / "sample_submission.csv", {"A": ["a.png"]})
    assert m8.find_competition_root(tmp_path) == deep
    short = tmp_path / "s"
    (short / "test").mkdir(parents=True)
    write_sample(short / "sample_submission.csv", {"A": ["a.png"]})
    assert m8.find_competition_root(tmp_path) == short


def test_find_builder_and_rerun(tmp_path, monkeypatch):
    (tmp_path / "k" / "b" / "weights").mkdir(parents=True)
    (tmp_path / "k" / "b" / "weights" / "flexglue.pth").write_bytes(b"x")
    assert m8.find_builder(tmp_path) == tmp_path / "k" / "b"
    for k in ("KAGGLE_IS_COMPETITION_RERUN", "M8_RERUN"):
        monkeypatch.delenv(k, raising=False)
    assert not m8.is_rerun()
    monkeypatch.setenv("M8_RERUN", "1")
    assert m8.is_rerun()
    monkeypatch.delenv("M8_RERUN")
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")
    assert m8.is_rerun()


def test_install_offline_never_raises(tmp_path):
    out = m8.install_offline(tmp_path / "nope", mods=("definitely_not_a_module_xyz",))
    assert isinstance(out, dict) and out["requested"] and out["errors"]


def prep_env(tmp_path, scale=None):
    cfg = load_config("configs/default.yaml")
    cfg["pipeline"]["workers"]["chunk_images"] = 3
    cfg["pipeline"]["pairs"].update(match_budget_s=100, pairs_per_s=1, derate=0.5, k_min=3)
    cfgp = tmp_path / "cfg.json"
    cfgp.write_text(json.dumps(cfg))
    extp = tmp_path / "ext.json"
    extp.write_text(json.dumps({"n_kp": 40, "glob_dim": 16, "desc_shape": [4, 8, 8]}))
    root, names = make_comp(tmp_path)
    specs, _ = m8.resolve_specs(root / "sample_submission.csv", root)
    sp = tmp_path / "specs.json"
    sp.write_text(json.dumps(specs))
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    env.pop("IMC_GUARD_SCALE", None)
    if scale:
        env["IMC_GUARD_SCALE"] = str(scale)
    return cfgp, extp, sp, env


def run_prepare(tmp_path, env, cfgp, extp, sp, *extra):
    cmd = [sys.executable, "-m", "imc.prepare", "--config", str(cfgp), "--start", repr(__import__("time").time()), "--specs", str(sp),
           "--out", str(tmp_path / "handles.json"), "--cache-root", str(tmp_path / "cache"), "--ext-json", str(extp),
           "--factory", "imc.workers:StubExtractor", "--devices", "[null]", "--report", str(tmp_path / "rep.json"), *extra]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)


def test_prepare_child_and_max_pairs(tmp_path):
    cfgp, extp, sp, env = prep_env(tmp_path)
    r = run_prepare(tmp_path, env, cfgp, extp, sp, "--max-pairs", "4")
    assert r.returncode == 0, r.stdout + r.stderr
    handles = json.loads((tmp_path / "handles.json").read_text())
    assert sorted(handles) == ["A", "B"]
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["stopped"] is False and rep["handles"] == 2
    for d, f in handles.items():
        assert len(cache.load_pairs(f)) == 4 == rep["folders"][d]["n_pairs"]
        assert cache.load_pairs_meta(f)["n_pairs"] == 4
        assert rep["folders"][d]["failed_images"] == 0
    assert not list(tmp_path.glob("*.tmp"))


def test_prepare_without_max_pairs_lists_only_folders_with_pairs(tmp_path):
    cfgp, extp, sp, env = prep_env(tmp_path)
    r = run_prepare(tmp_path, env, cfgp, extp, sp)
    assert r.returncode == 0, r.stdout + r.stderr
    handles = json.loads((tmp_path / "handles.json").read_text())
    for f in handles.values():
        assert len(cache.load_pairs(f)) > 4


def test_prepare_stopped_gives_no_handles(tmp_path):
    cfgp, extp, sp, env = prep_env(tmp_path, scale=1e-9)
    r = run_prepare(tmp_path, env, cfgp, extp, sp)
    assert r.returncode == 1, r.stdout + r.stderr
    assert not (tmp_path / "handles.json").exists()
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["handles"] == 0 and rep["stopped"] is True


def test_guard_ignores_prepare_frac():
    from imc.guard import Deadline
    cfg = load_config("configs/default.yaml")
    assert cfg["guard"]["prepare_frac"] == 0.35
    dl = Deadline.from_cfg(cfg["guard"], start=100.0)
    assert dl.cheap_end == 100.0 + cfg["guard"]["cheap_end_s"]
    assert abs(m8.prepare_stop_time(cfg, 100.0) - (100.0 + 0.35 * cfg["guard"]["cheap_end_s"])) < 1e-6


def test_builder_output():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_m8_run.py")], cwd=ROOT, check=True, capture_output=True)
    text = (ROOT / "notebooks" / "m8_run.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    b = tree.body
    assert isinstance(b[0], ast.Import) and b[0].names[0].name == "time"
    assert isinstance(b[1], ast.Assign) and b[1].targets[0].id == "START"
    assert [n.targets[0].id for n in b[2:4]] == ["SOURCES", "CFG_JSON"]
    ns = {}
    for node in b[2:4]:
        exec(compile(ast.Module([node], []), "m8", "exec"), ns)
    cfg = json.loads(ns["CFG_JSON"])
    assert cfg["guard"]["min_covisibility"] == 0.7 and cfg["guard"]["map_slots"] == 1 and "colmap" in cfg and "pipeline" in cfg
    assert set(ns["SOURCES"]) == {f"imc/{p.name}" for p in (ROOT / "imc").glob("*.py")}
    for must in ("imc/prepare.py", "imc/m8.py", "imc/runner.py", "imc/isolate.py", "imc/guard.py", "imc/safe_csv.py", "imc/config.py",
                 "imc/submission.py", "imc/assign.py", "imc/colmap_bridge.py", "imc/m6_stage.py"):
        assert must in ns["SOURCES"]
    body = text.split("CFG_JSON = ", 1)[1].split("\n", 1)[1]
    for bad in ("ETs", "stairs", "1945", "== 13", "train_labels"):
        assert bad not in body, bad


def test_install_offline_records_per_module_and_is_rerun(tmp_path, monkeypatch):
    out = m8.install_offline(tmp_path / "nope", mods=("nonexistent_mod_a", "nonexistent_mod_b", "pycolmap_x_missing"))
    assert set(out["per_module"]) == {"nonexistent_mod_a", "nonexistent_mod_b", "pycolmap_x_missing"}
    assert all(v != "ok" for v in out["per_module"].values())
    monkeypatch.delenv("M8_RERUN", raising=False)
    for v, want in (("", False), ("0", False), ("false", False), ("No", False), ("True", True), ("anything", True), ("1", True)):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", v)
        assert m8.is_rerun() is want, v


def test_notebook_falls_back_to_any_sample(tmp_path):
    """No sample has a sibling test/: the notebook still writes a valid all-outliers submission.csv."""
    inp, work = tmp_path / "in", tmp_path / "work"
    (inp / "c").mkdir(parents=True)
    write_sample(inp / "c" / "sample_submission.csv", {"A": ["a.png", "b.png"]})
    env = dict(os.environ, M8_LOCAL="1", M8_INPUT=str(inp), M8_WORK=str(work))
    env.pop("M8_COMP_ROOT", None)
    r = subprocess.run([sys.executable, str(ROOT / "notebooks" / "m8_run.py")], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    from imc.submission import validate_submission
    assert validate_submission(work / "submission.csv", inp / "c" / "sample_submission.csv") == []
    assert "root_error" in json.loads((work / "m8_results.json").read_text())


def test_quick_save_filter(monkeypatch):
    """Save run: only the smallest folder is mapped; competition rerun: every folder."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("b8", ROOT / "scripts" / "build_m8_run.py")
    b8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b8)
    code = "\n".join(l[8:] for l in b8.QUICK_SAVE_FILTER.strip("\n").split("\n"))
    def run(rerun):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1" if rerun else "")
        ns = {"m8": m8, "log": lambda s: None,
              "specs": {"big": {"images": ["a", "b", "c"]}, "small": {"images": ["a"]}, "mid": {"images": ["a", "b"]}},
              "sources": {"big": "train", "small": "train", "mid": "train", "gone": "missing"}}
        exec(code, ns)
        return ns["specs"], ns["sources"]
    specs, sources = run(False)
    assert list(specs) == ["small"] and sources == {"big": "quick_skipped", "small": "train", "mid": "quick_skipped", "gone": "quick_skipped"}
    specs, sources = run(True)
    assert set(specs) == {"big", "small", "mid"} and sources["gone"] == "missing"
