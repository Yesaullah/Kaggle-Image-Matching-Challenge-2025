"""M10 / M11 Kaggle kernel builders and the results table. The mapping-arm dry run needs pycolmap (build/m3venv)."""
import ast
import json
import os
import runpy
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_m10_audit  # noqa: E402
import build_m11_arms  # noqa: E402
import build_m11_match  # noqa: E402
import results_table  # noqa: E402


@pytest.fixture(scope="module")
def notebooks(tmp_path_factory):
    d = tmp_path_factory.mktemp("nb")
    return {"m10_audit": build_m10_audit.build(d / "m10_audit.py"),
            "m11_match": build_m11_match.build(d / "m11_match.py"),
            **{k: build_m11_arms.build(d / f"{k}.py", v) for k, v in build_m11_arms.DEFAULT_VARIANTS.items()}}


def sources_of(path: Path) -> dict:
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "SOURCES":
            return ast.literal_eval(node.value)
    raise AssertionError("no SOURCES")


def local_imports(rel: str, text: str) -> set[str]:
    """Files of this project that `text` imports anywhere (also inside functions)."""
    def files(module: str):
        base = module.replace(".", "/")
        return [f for f in (base + ".py", base + "/__init__.py") if (ROOT / f).is_file()]

    out = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.update(files(a.name))
        elif isinstance(node, ast.ImportFrom):
            parent = rel.split("/")[:-1]
            base = parent[:len(parent) - node.level + 1] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            out.update(files(module))
            for a in node.names:
                out.update(files(f"{module}.{a.name}"))
    return {f for f in out if f.split("/")[0] in ("imc", "tools")}


@pytest.mark.parametrize("name", ["m10_audit", "m11_match", "m11_arms_a", "m11_arms_b", "m11_arms_c"])
def test_notebook_compiles_and_embeds_every_import(notebooks, name):
    path = notebooks[name]
    text = path.read_text(encoding="utf-8")
    compile(text, str(path), "exec")
    src = sources_of(path)
    wanted = local_imports("main.py", text)
    for rel, code in src.items():
        compile(code, rel, "exec")
        wanted |= local_imports(rel, code)
    assert not wanted - set(src), f"imported but not embedded: {sorted(wanted - set(src))}"
    assert all(src[rel] == (ROOT / rel).read_text(encoding="utf-8") for rel in src)


def m3python():
    for p in (ROOT / "build" / "m3venv" / "Scripts" / "python.exe", ROOT / "build" / "m3venv" / "bin" / "python"):
        if p.is_file():
            return str(p)
    return None


@pytest.mark.parametrize("name", ["m10_audit", "m11_match", "m11_arms_a"])
def test_embedded_sources_import_on_their_own(notebooks, name, tmp_path):
    """Unpack SOURCES and import every module in a fresh interpreter that sees only the unpacked files."""
    python = m3python() or sys.executable
    mods = []
    for rel, code in sources_of(notebooks[name]).items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")
        if rel.startswith("imc/"):
            mods.append(rel[:-3].replace("/", ".").removesuffix(".__init__"))
    script = (f"import importlib, imc\nassert imc.__file__.startswith({str(tmp_path)!r})\n"
              f"for m in {mods!r}:\n    importlib.import_module(m)\n")
    if name != "m11_match":
        script += "from imc import audit\naudit.load_metric()\n"
    r = subprocess.run([python, "-c", script], cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(tmp_path)),
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]


def test_arm_spec(notebooks, tmp_path):
    def parsed(name):
        ns = runpy.run_path(str(notebooks[name]), run_name="nb")
        return [(a["name"], a["kind"], a["seed"], a["frac"]) for a in ns["parse_arms"](ns["ARMS_SPEC"])]

    assert parsed("m11_arms_a") == [(f"k4s{i}", "base", i, 1.0) for i in range(3)]
    assert parsed("m11_arms_b") == [("k10up", "merged", 0, 1.0)]
    assert parsed("m11_arms_c") == [("k10s1", "merged", 1, 1.0)]
    for bad in ("a:base", "a:other:0", "a:base:0,a:base:1"):
        with pytest.raises(ValueError):
            build_m11_arms.build(tmp_path / "x.py", bad)
    assert not (tmp_path / "x.py").exists()


def test_default_build_keeps_arms_a(tmp_path, monkeypatch):
    built = []
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "notebooks" / "m11_arms_a.py").write_text("held")
    monkeypatch.setattr(build_m11_arms, "ROOT", tmp_path)
    monkeypatch.setattr(build_m11_arms, "build", lambda out, arms: built.append(out.stem) or out)
    build_m11_arms.main([])
    assert built == ["m11_arms_b", "m11_arms_c"]
    assert (tmp_path / "notebooks" / "m11_arms_a.py").read_text() == "held"


def test_score_order_and_threads(notebooks, monkeypatch):
    ns = runpy.run_path(str(notebooks["m11_arms_b"]), run_name="nb")
    n = {"ETs": 22, "stairs": 51, "amy_gardens": 200, "fbk_vineyard": 163, "imc2023_haiper": 54, "small": 30, "big": 225}
    assert sorted(n, key=lambda d: ns["score_priority"](d, n[d])) == [
        "fbk_vineyard", "amy_gardens", "stairs", "imc2023_haiper", "ETs", "big", "small"]
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    for v in names:
        monkeypatch.setenv(v, "4")
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)                    # do not limit the test process itself
    assert ns["single_blas_thread"]() == "env only"
    assert [os.environ[v] for v in names] == ["1", "1", "1"]


def test_find_submission(notebooks, tmp_path, monkeypatch):
    monkeypatch.delenv("M10_SUBMISSION", raising=False)
    ns = runpy.run_path(str(notebooks["m10_audit"]), run_name="nb")
    for rel in ("competitions/imc/sample_submission.csv", "notebooks/u/imc-m8-run/submission.csv", "datasets/other/submission.csv"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    assert ns["find_submission"](tmp_path) == tmp_path / "notebooks/u/imc-m8-run/submission.csv"
    (tmp_path / "notebooks/u/imc-m8-run/submission.csv").unlink()
    (tmp_path / "datasets/other/submission.csv").unlink()
    with pytest.raises(FileNotFoundError):
        ns["find_submission"](tmp_path)


def test_filtered_store(notebooks, tmp_path):
    ns = runpy.run_path(str(notebooks["m11_arms_b"]), run_name="nb")
    count = np.array([2, 3, 0, 1], np.int64)
    idx = np.arange(12, dtype=np.uint16).reshape(6, 2)
    np.savez(tmp_path / "matches_k10.npz", version=1, n_cheap=10000, i=np.arange(4), j=np.arange(4) + 1,
             status=np.array([1, 1, 2, 1], np.uint8), covis=np.array([.9, .8, np.nan, .75], np.float32),
             stop_layer=np.array([3, 4, -1, 5], np.int16), sec=np.ones(4, np.float32), count=count, idx=idx,
             score=np.arange(6, dtype=np.float16))
    ns["filtered_store"](tmp_path, "k10f0500", np.array([3, 0]))
    with np.load(tmp_path / "matches_k10f0500.npz") as z:
        assert z["status"].tolist() == [1, 0, 0, 1] and z["count"].tolist() == [2, 0, 0, 1]
        assert z["idx"].tolist() == idx[[0, 1, 5]].tolist() and z["score"].tolist() == [0, 1, 5]
        assert np.isnan(z["covis"][1]) and z["stop_layer"].tolist() == [3, -1, -1, 5] and z["n_cheap"] == 10000


# ---------------------------------------------------------------- results table

def fake_results(variant, arms, values, registered, **folder_extra):
    spec = [{"name": n, "kind": k, "seed": s, "frac": 1.0} for n, k, s in arms]
    folders = {n: {d: {"status": "ok", "images": 10, "wall_s": 20.0, "registered": registered[n][d],
                       **folder_extra.get(f"{n}_{d}", {})} for d in values[n]} for n, _, _ in arms}
    scores = {n: {d: {"score": v} for d, v in values[n].items()} for n, _, _ in arms}
    return {"variant": variant, "arms": spec, "folders": folders, "scores": scores, "complete": True, "wall_s": 100,
            "identity": {}}


def results_inputs(tmp_path):
    """Three base seeds, a two-seed merged configuration (every guard trigger) and a one-seed full10 configuration."""
    base = [("k4s0", "base", 0), ("k4s1", "base", 1), ("k4s2", "base", 2)]
    nine = dict.fromkeys("abcefz", 9)
    a = fake_results("a", base, {"k4s0": {"a": 50, "b": 60, "c": 70, "e": 40, "z": 10, "f": 1},
                                 "k4s1": {"a": 52, "b": 60, "c": 71, "e": 40, "z": 10, "f": 1},
                                 "k4s2": {"a": 48, "b": 60, "c": 69, "e": 40, "z": 10, "f": 1}},
                     {n: nine for n, _, _ in base}, k4s2_f={"clipped_by_global_cap": True})
    b = fake_results("b", [("k10up", "merged", 0)], {"k10up": {"a": 60, "b": 90, "c": 20, "e": 50, "z": 99}},
                     {"k10up": {**nine, "b": 5}}, k10up_a={"up_selected": 100, "up_used": 50}, k10up_c={"status": "killed"},
                     k10up_e={"wall_s": 260.0, "t_assemble": 10.0}, k10up_z={"clipped_by_global_cap": True})
    c = fake_results("c", [("k10s1", "merged", 1)], {"k10s1": {"a": 62, "b": 70, "c": 76, "e": 44, "z": 99}},
                     {"k10s1": nine}, k10s1_e={"wall_s": 249.0, "t_assemble": 10.0}, k10s1_z={"status": "skipped_time"})
    d = fake_results("d", [("k10full", "full10", 0)], {"k10full": {"a": 80, "b": 30, "c": 60, "e": 35}},
                     {"k10full": {**nine, "b": 1, "c": 1, "e": 1}})
    files = []
    for name, r in zip("abcd", (a, b, c, d)):
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
        files.append(str(tmp_path / f"{name}.json"))
    (tmp_path / "m8.csv").write_text("dataset,score,mAA\na,50.0,1\nb,61.0,1\nc,70.0,1\nz,11.0,1\nq,5.0,1\n")
    (tmp_path / "m6.csv").write_text("dataset,score,arm\na,50.0,cov07\nb,60.0,cov07\nc,70.0,cov07\nz,11.0,cov07\nq,5.0,cov07\n"
                                     "a,1.0,base\nb,61.0,base\n")
    (tmp_path / "cfg.yaml").write_text("upgrade:\n  per_image_s: 20\n  map_floor_s: 300\n")
    opts = ["--m8-scores", str(tmp_path / "m8.csv"), "--m6-scores", str(tmp_path / "m6.csv"), "--config", str(tmp_path / "cfg.yaml")]
    return files, opts


def test_results_table(tmp_path):
    files, opts = results_inputs(tmp_path)
    (tmp_path / "m.json").write_text(json.dumps({"wall_s": 7200, "match_total": {"pairs_per_s": 6.5}}))
    argv = [*files, *opts, "--match-results", str(tmp_path / "m.json"), "--out", str(tmp_path / "t.md"),
            "--log", str(tmp_path / "runs.jsonl")]
    assert results_table.main(argv) == 0 and results_table.main(argv) == 0
    arms, folders, scores, _ = results_table.load(files)
    cap = results_table.production_cap(tmp_path / "cfg.yaml")
    m8 = results_table.read_scores(tmp_path / "m8.csv")
    m6 = results_table.read_scores(tmp_path / "m6.csv", "cov07")
    c = results_table.compare(arms, folders, scores, cap, m8, m6)
    assert sorted(c["base_mean"]) == ["a", "b", "c", "e", "z"]                  # f: one base seed was clipped
    up = c["configs"]["k10up+k10s1"]
    assert up["guarded_deltas"] == pytest.approx({"a": 11, "b": 5, "c": 3, "e": 2, "z": 0})
    assert up["deltas"] == pytest.approx({"a": 11, "b": 20, "c": -22, "e": 7})  # raw needs both seeds: no z
    assert (up["n_common"], up["n_raw"]) == (5, 4)
    assert up["guarded_delta"] == pytest.approx(4.2) and up["median_delta"] == pytest.approx(9.0)
    assert up["guarded_kept_base"] == ["k10up/b (registered 5 < 9)", "k10up/c (killed)",
                                       "k10up/e (250 s x 1.25 > cap 300 s)", "k10s1/z (skipped_time)"]
    assert up["left_out"] == ["k10up/z (clipped by the kernel's global cap)"]
    base_diffs = [-2, 2, 4, -1, 1, 2] + [0] * 9                                 # 3 seed pairs x 5 datasets
    sd = statistics.stdev(base_diffs + [0, 1, 0, 0])                            # plus M8 - M6 on a, b, c, z
    assert up["noise_n"] == 19 and up["noise_sd"] == pytest.approx(sd)
    assert up["threshold"] == pytest.approx(2 * sd / 5 ** 0.5) and up["score_rule"] is True
    assert up["s_per_image_max"] == 25.0 and up["s_per_image_max_dataset"] == "e"
    assert up["s_per_image_mean"] == pytest.approx((6 * 2.0 + 25.0 + 23.9) / 8, abs=0.01)
    full = c["configs"]["k10full"]                                              # guarded gain, raw median negative
    assert full["guarded_delta"] == pytest.approx(7.5) and full["median_delta"] == pytest.approx(-7.5)
    assert full["n_common"] == 4 and full["guarded_delta"] > full["threshold"] and full["score_rule"] is False
    assert c["arms"]["k10up"]["low_up_coverage"] == ["a"]
    h = c["harness"]
    assert h["agreed"] == ["a", "c", "q", "z"] and h["not_run"] == ["q"] and h["max_abs_diff"] == 1.0
    assert h["mismatch"] == {"z": [10.0, 11.0]}
    one = results_table.compare([x for x in arms if x["name"] not in ("k4s0", "k4s2")], folders, scores, cap)
    assert one["configs"]["k10full"]["score_rule"] is None and one["harness"] is None
    alone = results_table.compare(arms, folders, scores, cap)                   # no free pair
    assert alone["configs"]["k10up+k10s1"]["noise_n"] == 15 and not alone["free_pair"]
    md = (tmp_path / "t.md").read_text(encoding="utf-8")
    assert "| k10up+k10s1 | 5 / 4 |" in md and "Harness check: base seed 0 equals M6 cov07 on 2 of 3" in md
    lines = (tmp_path / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["gpu_hours"] == 2.0
    assert results_table.main([*files, "--m8-scores", str(tmp_path / "none.csv"), "--no-log"]) == 0


# ---------------------------------------------------------------- local dry run of the arms kernel

def synthetic_mounts(inp: Path):
    """Competition labels and images plus M5-like (4k) and M11-like (10k) outputs for one synthetic folder."""
    from tests.synth import make_folder

    from imc import audit, cache
    from imc.pairs import PairList

    comp = inp / "competition"
    fm, gt = make_folder(comp / "tmp", seed=0, n_scenes=2, n_cams=8, n_distractors=2)
    shutil.move(str(fm.image_dir), str(comp / "train" / "syn"))
    names = fm.images
    keys = sorted(fm.pairs)
    i = np.array([names.index(a) for a, _ in keys], np.uint32)
    j = np.array([names.index(b) for _, b in keys], np.uint32)
    p = len(keys)
    same = np.array([gt[a][0] == gt[b][0] >= 0 for a, b in keys])
    count = np.array([len(fm.pairs[k].idx) for k in keys], np.int64)
    store = dict(version=1, i=i, j=j, status=np.ones(p, np.uint8), covis=np.where(same, 0.95, 0.1).astype(np.float32),
                 stop_layer=np.full(p, 5, np.int16), sec=np.zeros(p, np.float32), count=count,
                 idx=np.concatenate([fm.pairs[k].idx for k in keys]).astype(np.uint16),
                 score=np.ones(int(count.sum()), np.float16))
    manifest = {"dataset": "syn", "image_dir": "/nowhere", "images": names, "fingerprint": "f",
                "sizes": {n: list(fm.image_sizes[n]) for n in names}}
    pl = PairList(i, j, np.linspace(1, 0, p).astype(np.float32), np.zeros(p, np.uint8), np.zeros(p, np.float32))
    for sub, pre, n_cheap in (("m5/m5_out", "", 4096), ("k10/k10_out", "k10_", 10000)):
        d = inp / sub
        d.mkdir(parents=True)
        (d / f"{pre}manifest_syn.json").write_text(json.dumps(manifest))
        np.savez(d / f"{pre}matches_syn.npz", n_cheap=n_cheap, **store)
        cache.save_pairs(d, pl)
        os.replace(d / "pairs.npz", d / f"{pre}pairs_syn.npz")
        np.savez(d / f"{pre}kp_syn.npz", **{f"kp{k}": fm.keypoints[n] for k, n in enumerate(names)})
    rows, thr = [], []
    for n in names:
        s, R, t = gt[n]
        rows.append({"dataset": "syn", "scene": "outliers" if s < 0 else f"s{s}", "image": n,
                     "rotation_matrix": audit.NAN_R if s < 0 else audit._fmt(R),
                     "translation_vector": audit.NAN_T if s < 0 else audit._fmt(t)})
    thr = [{"dataset": "syn", "scene": f"s{s}", "thresholds": "0.05;0.1;0.2;0.5;1;2"} for s in (0, 1)]
    audit.write_rows(comp / "train_labels.csv", rows, audit.COLUMNS)
    audit.write_rows(comp / "train_thresholds.csv", thr, ["dataset", "scene", "thresholds"])


@pytest.mark.slow
def test_arms_dry_run(tmp_path):
    python = m3python()
    if not python:
        pytest.skip("build/m3venv (pycolmap) not present")
    synthetic_mounts(tmp_path / "input")
    spec = "k4s0:base:0,k4s1:base:1,k10up:merged:0:1.0,k10half:merged:0:0.5,k10full:full10:0"
    nb = build_m11_arms.build(tmp_path / "m11_arms_t.py", spec)
    env = dict(os.environ, M11_INPUT=str(tmp_path / "input"), M11_WORK=str(tmp_path / "work"), M11_TOTAL_S="900",
               M11_SCORE_RESERVE_S="60", M11_CAP_MIN_S="120", M11_CAP_PER_IMAGE_S="5", M11_MIN_SLOT_S="1",
               M11_THREADS="2", M11_WORKERS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([python, str(nb)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1000)
    res = json.loads((tmp_path / "work" / "m11_arms_t_results.json").read_text(encoding="utf-8"))
    assert r.returncode == 0 and "fatal" not in res, (res.get("traceback"), r.stderr[-2000:])
    assert res["identity"]["syn"]["ok"], res["identity"]
    for arm in ("k4s0", "k4s1", "k10up", "k10half", "k10full"):
        f = res["folders"][arm]["syn"]
        assert f["status"] == "ok" and f["registered"] >= 14 and not f["clipped_by_global_cap"], f
        assert res["scores"][arm]["syn"]["score"] > 80, res["scores"][arm]
        assert (tmp_path / "work" / "m11_arms_t_out" / f"{arm}.csv").is_file()
    assert res["folders"]["k10up"]["syn"]["up_used"] == res["folders"]["k10up"]["syn"]["up_selected"]
    half = res["folders"]["k10half"]["syn"]
    assert 0 < half["up_selected"] < res["folders"]["k10up"]["syn"]["up_selected"] and half["up_used"] == half["up_selected"]
    assert half["pairs_kept"] == res["folders"]["k4s0"]["syn"]["pairs_kept"]
    assert res["complete"] and not res["not_scored"]
    assert res["scoring_threads"].startswith("env")
    table = results_table.main([str(tmp_path / "work" / "m11_arms_t_results.json"), "--no-log",
                                "--m8-scores", "", "--m6-scores", ""])
    assert table == 0


@pytest.mark.slow
def test_arms_colmap_overrides_dry_run(tmp_path):
    python = m3python()
    if not python:
        pytest.skip("build/m3venv (pycolmap) not present")
    synthetic_mounts(tmp_path / "input")
    over = {"cs0": {"camera_mode": "PER_SIZE", "camera_model": "SIMPLE_PINHOLE"}, "v2": {"verify": {"max_error": 2.0}}}
    nb = build_m11_arms.build(tmp_path / "m12_calib_t.py", "k4s0:base:0,cs0:base:0,v2:base:1", over)
    with pytest.raises(ValueError):
        build_m11_arms.build(tmp_path / "bad.py", "k4s0:base:0", {"nope": {}})
    env = dict(os.environ, M11_INPUT=str(tmp_path / "input"), M11_WORK=str(tmp_path / "work"), M11_TOTAL_S="900",
               M11_SCORE_RESERVE_S="60", M11_CAP_MIN_S="120", M11_CAP_PER_IMAGE_S="5", M11_MIN_SLOT_S="1",
               M11_THREADS="2", M11_WORKERS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([python, str(nb)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1000)
    res = json.loads((tmp_path / "work" / "m12_calib_t_results.json").read_text(encoding="utf-8"))
    assert r.returncode == 0 and "fatal" not in res, (res.get("traceback"), r.stderr[-2000:])
    assert res["arm_colmap"] == over
    for arm in ("k4s0", "cs0", "v2"):
        f = res["folders"][arm]["syn"]
        assert f["status"] == "ok" and f["registered"] >= 14, f
        assert res["scores"][arm]["syn"]["score"] > 80, res["scores"][arm]
    assert res["complete"]
    ns = {"json": json}
    exec(build_m11_arms.BODY[build_m11_arms.BODY.index("def arm_cfg"):build_m11_arms.BODY.index("def save_json")], ns)
    base = {"camera_model": "SIMPLE_RADIAL", "verify": {"min_num_inliers": 15, "max_error": 4.0}}
    cfg = ns["arm_cfg"](base, {"verify": {"max_error": 2.0}}, 3)
    assert cfg == {"camera_model": "SIMPLE_RADIAL", "verify": {"min_num_inliers": 15, "max_error": 2.0}, "random_seed": 3}
    assert base["verify"]["max_error"] == 4.0


def test_arms_topk_dry_run(tmp_path):
    python = m3python()
    if not python:
        pytest.skip("build/m3venv (pycolmap) not present")
    synthetic_mounts(tmp_path / "input")
    with pytest.raises(ValueError):
        build_m11_arms.build(tmp_path / "bad.py", "t:topk:0")
    with pytest.raises(ValueError):
        build_m11_arms.build(tmp_path / "bad.py", "t:topk:0:5000")
    nb = build_m11_arms.build(tmp_path / "m16_topk_t.py", "k4s0:base:0,t4k:topk:0:4096,tres:topk:0:0,t8:topk:0:8")
    env = dict(os.environ, M11_INPUT=str(tmp_path / "input"), M11_WORK=str(tmp_path / "work"), M11_TOTAL_S="900",
               M11_SCORE_RESERVE_S="60", M11_CAP_MIN_S="120", M11_CAP_PER_IMAGE_S="5", M11_MIN_SLOT_S="1",
               M11_THREADS="2", M11_WORKERS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([python, str(nb)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1000)
    res = json.loads((tmp_path / "work" / "m16_topk_t_results.json").read_text(encoding="utf-8"))
    assert r.returncode == 0 and "fatal" not in res, (res.get("traceback"), r.stderr[-2000:])
    f = res["folders"]
    assert f["t4k"]["syn"]["topk_kept_share"] == 1.0
    assert f["t4k"]["syn"]["registered"] == f["k4s0"]["syn"]["registered"]
    assert res["scores"]["t4k"]["syn"]["score"] == res["scores"]["k4s0"]["syn"]["score"]
    assert 0 < f["tres"]["syn"]["topk_k_min"] <= 4096 and f["tres"]["syn"]["status"] == "ok"
    assert f["t8"]["syn"]["topk_kept_share"] < 0.5
    ns = {"np": __import__("numpy"), "N_KP_BASE": 4096}
    exec(build_m11_arms.BODY[build_m11_arms.BODY.index("def k_for_long_side"):build_m11_arms.BODY.index("def assemble_arm")], ns)
    k = ns["k_for_long_side"]
    assert (k(1024), k(1000), k(640), k(300), k(999)) == (4096, 4096, 1600, 1024, 3898)
