"""Tier 2: synthetic projection test through database, verification and mapping, plus failure modes."""
import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest

pycolmap = pytest.importorskip("pycolmap")

from imc import colmap_bridge as cb  # noqa: E402
from imc.assign import models_to_assignment, rows_for_dataset  # noqa: E402
from imc.matchset import FolderMatches, PairMatches, load_npz, save_npz, validate  # noqa: E402
from imc.submission import NAN_R, NAN_T  # noqa: E402
from tests.synth import make_folder, pose_errors  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return make_folder(tmp_path_factory.mktemp("synth"))


@pytest.fixture(scope="module")
def result(synth, tmp_path_factory):
    fm, _ = synth
    return cb.run_folder(fm, {"verify": {"max_error": 4.0}}, tmp_path_factory.mktemp("work"))


def test_two_scenes_recovered(synth, result):
    fm, gt = synth
    assert result.status == "ok", result.message
    big = [m for m in result.models if len(m) >= 7]
    assert len(big) == 2, [len(m) for m in result.models]
    asg = models_to_assignment(result.models, min_model_size=3)
    # distractors in no model; each real model maps to exactly one scene
    for n, (s, _, _) in gt.items():
        if s == -1:
            assert n not in asg, f"distractor {n} registered"
    scenes = {}
    for n, (cl, _) in asg.items():
        scenes.setdefault(cl, set()).add(gt[n][0])
    assert all(len(v) == 1 for v in scenes.values()), scenes
    for cl in scenes:
        est = {n: p for n, (c, p) in asg.items() if c == cl}
        rot, cen = pose_errors(est, {n: (gt[n][1], gt[n][2]) for n in est})
        print(cl, len(est), "rot err deg", round(rot, 3), "centre err / radius", round(cen, 4))
        assert rot < 1.0 and cen < 0.01


def test_rows_use_sample_ids_and_nan_for_missing(synth, result):
    fm, gt = synth
    sample = [{"image_id": f"synthetic_{n}_hidden", "dataset": "synthetic", "image": n} for n in fm.images]
    rows = rows_for_dataset(sample, models_to_assignment(result.models))
    assert [r["image_id"] for r in rows] == [s["image_id"] for s in sample]
    d = [r for r in rows if r["image"].startswith("zz_")]
    assert d and all(r["scene"] == "outliers" and r["rotation_matrix"] == NAN_R and r["translation_vector"] == NAN_T for r in d)


def test_write_matches_swaps_columns_for_reversed_ids(tmp_path):
    """The raw-SQL danger from the plan: the API canonicalises pair order; reading (1,2) after writing (2,1) swaps columns."""
    import cv2
    for i in range(2):
        cv2.imwrite(str(tmp_path / f"i{i}.jpg"), np.full((60, 80, 3), 128, np.uint8))
    db = tmp_path / "d.db"
    pycolmap.Database.open(str(db)).close()
    pycolmap.import_images(str(db), str(tmp_path), pycolmap.CameraMode.PER_IMAGE, ["i0.jpg", "i1.jpg"], pycolmap.ImageReaderOptions())
    with pycolmap.Database.open(str(db)) as d:
        d.write_matches(2, 1, np.array([[3, 7]], np.uint32))
        assert np.asarray(d.read_matches(1, 2)).tolist() == [[7, 3]]


def test_legacy_official_database_helper_outcome(synth, tmp_path, record_property):
    """Plan Q2: try the pre-4.0 official helper (tools/imc25_utils/database.py) through the same mapper; record the outcome."""
    fm, gt = synth
    spec = importlib.util.spec_from_file_location("legacy_db", ROOT / "tools" / "imc25_utils" / "database.py")
    mod = importlib.util.module_from_spec(spec)
    outcome = "unknown"
    try:
        spec.loader.exec_module(mod)
        db = mod.COLMAPDatabase.connect(str(tmp_path / "legacy.db"))
        db.create_tables()
        ids = {}
        for n in fm.images:
            cam = db.add_camera(2, 640, 480, np.array([768.0, 320, 240, 0.1]))
            ids[n] = db.add_image(n, cam)
            db.add_keypoints(ids[n], fm.keypoints[n])
        for (a, b), pm in fm.pairs.items():
            if len(pm.idx):
                db.add_matches(ids[a], ids[b], pm.idx.astype(np.uint32))
        db.commit()
        db.close()
        cfg = cb.default_cfg()
        cb.verify(tmp_path / "legacy.db", cfg)
        models = cb.map_models(tmp_path / "legacy.db", fm.image_dir, tmp_path / "sp", cfg)
        outcome = f"works: {sorted(len(m) for m in models)} images per model"
    except Exception as e:  # noqa: BLE001
        outcome = f"fails: {type(e).__name__}: {str(e)[:200]}"
    print("LEGACY HELPER OUTCOME:", outcome)
    record_property("legacy_helper", outcome)


def test_subprocess_roundtrip(synth, tmp_path):
    fm, _ = synth
    res = cb.run_in_subprocess(fm, None, tmp_path, deadline_s=180)
    assert res.status == "ok", res.message
    assert len([m for m in res.models if len(m) >= 7]) == 2


def test_killed_child_gives_all_nan_rows(synth, tmp_path):
    fm, _ = synth
    t0 = time.time()
    res = cb.run_in_subprocess(fm, None, tmp_path, deadline_s=0.3)
    assert time.time() - t0 < 30
    assert res.status == "killed" and res.models == []
    sample = [{"image_id": f"x_{n}", "dataset": "synthetic", "image": n} for n in fm.images]
    rows = rows_for_dataset(sample, models_to_assignment(res.models))
    assert all(r["scene"] == "outliers" and r["rotation_matrix"] == NAN_R for r in rows)


def test_no_pairs_and_invalid(synth, tmp_path):
    fm, _ = synth
    empty = FolderMatches(fm.dataset, fm.image_dir, fm.images, fm.keypoints, {}, fm.image_sizes)
    assert cb.run_folder(empty, None, tmp_path / "a").status == "no_pairs"
    a, b = sorted(fm.pairs)[0]
    bad = FolderMatches(fm.dataset, fm.image_dir, fm.images, fm.keypoints,
                        {(a, b): PairMatches(np.array([[10**6, 0]], np.uint32))}, fm.image_sizes)
    assert cb.run_folder(bad, None, tmp_path / "b").status == "invalid"
    with pytest.raises(ValueError):
        validate(bad)


def test_random_matches_only_gives_no_pairs_or_no_models(synth, tmp_path):
    fm, _ = synth
    rng = np.random.default_rng(1)
    pairs = {k: PairMatches(np.stack([rng.integers(0, len(fm.keypoints[k[0]]), 80),
                                      rng.integers(0, len(fm.keypoints[k[1]]), 80)], 1).astype(np.uint32)) for k in fm.pairs}
    junk = FolderMatches(fm.dataset, fm.image_dir, fm.images, fm.keypoints, pairs, fm.image_sizes)
    assert cb.run_folder(junk, None, tmp_path).status in {"no_pairs", "no_models"}


def test_npz_roundtrip(synth, tmp_path):
    fm, _ = synth
    save_npz(fm, tmp_path / "a.npz")
    g = load_npz(tmp_path / "a.npz")
    assert g.images == fm.images and g.dataset == fm.dataset and set(g.pairs) == set(fm.pairs)
    k = sorted(fm.pairs)[3]
    assert np.array_equal(g.pairs[k].idx, fm.pairs[k].idx)
    assert np.array_equal(g.keypoints[fm.images[0]], fm.keypoints[fm.images[0]])


def test_runtime_limit_returns_models_and_cancel_token_raises(synth, tmp_path):
    """Verified behaviour of the two soft limits (M6 gap). `max_runtime_seconds` alone: the mapper returns what it has.
    A cancelled token: pycolmap raises InterruptedError and discards its return value."""
    fm, _ = synth
    cfg = cb.default_cfg({"verify": {"max_error": 4.0}})
    db = tmp_path / "c.db"
    cb.build_database(fm, db, cfg)
    cb.verify(db, cfg)
    t0 = time.time()
    models = cb.map_models(db, fm.image_dir, tmp_path / "sp1", cfg, max_runtime_s=1)
    assert time.time() - t0 < 60 and isinstance(models, list)      # returns, does not raise
    token = pycolmap.CancellationToken()
    token.cancel()
    with pytest.raises(Exception) as ei:
        cb.map_models(db, fm.image_dir, tmp_path / "sp2", cfg, token=token)
    assert "cancel" in str(ei.value).lower() or isinstance(ei.value, InterruptedError)


def test_models_written_before_cancellation_are_recovered(synth, tmp_path, monkeypatch):
    """Found in M6 hardening: a run cancelled after COLMAP had written models used to report `killed` with every image an
    outlier, although sparse/0 was on disk (8 images, 300 points). It must now return `partial` with those models."""
    fm, _ = synth
    real = cb.map_models

    def map_then_cancel(db_path, image_dir, out_dir, cfg, max_runtime_s=None, token=None):
        real(db_path, image_dir, out_dir, cfg, max_runtime_s, token)   # models are now on disk
        token.cancel()
        raise InterruptedError("Operation cancelled")

    monkeypatch.setattr(cb, "map_models", map_then_cancel)
    res = cb.run_folder(fm, {"verify": {"max_error": 4.0}}, tmp_path, deadline_s=300)
    assert res.status == "partial", (res.status, res.message)
    assert len([m for m in res.models if len(m) >= 7]) == 2
    asg = models_to_assignment(res.models, min_model_size=3)
    assert len(asg) >= 14                                              # not "all outliers"


def test_cancel_with_nothing_on_disk_is_still_killed(synth, tmp_path):
    fm, _ = synth
    res = cb.run_folder(fm, None, tmp_path, deadline_s=cb.default_cfg()["deadline_margin_s"] + 0.2)
    assert res.status == "killed" and res.models == []


def _sized_folder(tmp_path, sizes):
    from PIL import Image
    names = []
    for i, s in enumerate(sizes):
        n = f"im{i}.png"
        Image.new("RGB", s).save(tmp_path / n)
        names.append(n)
    kp = {n: np.zeros((1, 2), np.float32) for n in names}
    return FolderMatches(dataset="t", image_dir=tmp_path, images=names, keypoints=kp, pairs={})


def test_camera_groups_modes(tmp_path):
    fm = _sized_folder(tmp_path, [(40, 30), (30, 40), (40, 30), (50, 20)])
    per_size = cb.camera_groups(fm, "PER_SIZE")
    assert [g for _, g in per_size] == [["im0.png", "im2.png"], ["im1.png"], ["im3.png"]]
    assert all(m == pycolmap.CameraMode.SINGLE for m, _ in per_size)
    assert cb.camera_groups(fm, "PER_IMAGE") == [(pycolmap.CameraMode.PER_IMAGE, fm.images)]
    with pytest.raises(ValueError):
        cb.camera_groups(fm, "SINGLE")


@pytest.mark.parametrize("mode,n_cams", [("PER_IMAGE", 4), ("PER_SIZE", 3)])
def test_build_database_camera_mode(tmp_path, mode, n_cams):
    fm = _sized_folder(tmp_path, [(40, 30), (30, 40), (40, 30), (50, 20)])
    db = tmp_path / "db.db"
    cb.build_database(fm, db, cb.default_cfg({"camera_mode": mode}))
    with pycolmap.Database.open(str(db)) as d:
        assert d.num_images() == 4
        assert d.num_cameras() == n_cams


def test_synth_maps_with_shared_camera(synth, tmp_path):
    fm, _ = synth
    res = cb.run_folder(fm, {"verify": {"max_error": 4.0}, "camera_mode": "PER_SIZE"}, tmp_path)
    assert res.status == "ok", res.message
    assert max(len(m) for m in res.models) >= 7


def test_split_enabled_runs_on_real_models(synth, result, tmp_path):
    """Split on: the pipeline records one split decision per model and, with min_child above the model sizes, keeps them."""
    fm, _ = synth
    res = cb.run_folder(fm, {"verify": {"max_error": 4.0}, "split": {"enabled": True, "min_child": 50}}, tmp_path)
    assert res.status == "ok", res.message
    assert len(res.stats["split"]) == len(res.models) == len(result.models)
    assert all(i.get("reason") == "small" for i in res.stats["split"])
    assert sorted(map(len, res.models)) == sorted(map(len, result.models))
    # and the track graph is real: small min_child lets propose look at each model
    res2 = cb.run_folder(fm, {"verify": {"max_error": 4.0}, "split": {"enabled": True, "min_child": 3}}, tmp_path / "b")
    assert all("error" not in i for i in res2.stats["split"]), res2.stats["split"]



def test_k_for_long_side_matches_arms_rule():
    # same rule as scripts/build_m11_arms.k_for_long_side (m16 kres arms)
    assert cb.k_for_long_side(1000) == 4096 and cb.k_for_long_side(2000) == 4096
    assert cb.k_for_long_side(999) == 3898 and cb.k_for_long_side(640) == 1600 and cb.k_for_long_side(300) == 1024


def _topk_folder(tmp_path, size):
    fm = _sized_folder(tmp_path, [size] * 3)
    fm.keypoints = {n: np.zeros((4096, 2), np.float32) for n in fm.images}
    a, b, c = fm.images
    idx = np.array([[0, 0], [1599, 10], [1600, 10], [10, 4000]], np.uint32)
    fm.pairs = {(a, b): PairMatches(idx, np.ones(4, np.float32), 0.9),
                (a, c): PairMatches(np.array([[2000, 2000]], np.uint32), None, 0.8)}
    return fm


def test_small_topk_applies_on_small_folder(tmp_path):
    fm = _topk_folder(tmp_path, (640, 480))
    out, info = cb.small_folder_topk(fm, {"enabled": True})
    a, b, c = fm.images
    assert info["applied"] and info["k_mean"] == 1600.0
    assert out.pairs[(a, b)].idx.tolist() == [[0, 0], [1599, 10]] and len(out.pairs[(a, b)].score) == 2
    assert out.pairs[(a, b)].pair_score == 0.9 and (a, c) not in out.pairs
    assert info["pairs_before"] == 2 and info["pairs_after"] == 1 and info["kept_share"] == 0.4
    assert out.keypoints is fm.keypoints and len(fm.pairs[(a, b)].idx) == 4      # input untouched


def test_small_topk_skips_large_folder(tmp_path):
    fm = _topk_folder(tmp_path, (1200, 800))
    out, info = cb.small_folder_topk(fm, {"enabled": True})
    assert out is fm and not info["applied"] and info["k_mean"] == 4096.0


def test_small_topk_in_run_folder_records_stats(synth, tmp_path):
    fm, _ = synth
    res = cb.run_folder(fm, {"verify": {"max_error": 4.0}, "small_topk": {"enabled": True}}, tmp_path)
    assert "small_topk" in res.stats and "error" not in res.stats["small_topk"], res.stats.get("small_topk")


def test_mapper_inner_options_reach_the_mapper(synth, tmp_path):
    fm, _ = synth
    ok = cb.run_folder(fm, {"verify": {"max_error": 4.0}, "mapper_inner": {"abs_pose_min_num_inliers": 15,
                                                                          "abs_pose_min_inlier_ratio": 0.15}}, tmp_path / "a")
    assert ok.status == "ok", ok.message
    bad = cb.run_folder(fm, {"verify": {"max_error": 4.0}, "mapper_inner": {"no_such_option": 1}}, tmp_path / "b")
    assert bad.status == "mapper_error" and "no_such_option" in bad.message
