"""M10 audit on tiny synthetic GT / submission files, scored with the official metric."""
import json

import numpy as np
import pytest

from imc import audit

DS = "syn"
THS = "0.01;0.02;0.05;0.1;0.25;0.5"


def rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def row(name, scene, R=None, c=None, ds=DS):
    if R is None:
        return {"dataset": ds, "scene": scene, "image": name, "rotation_matrix": audit.NAN_R, "translation_vector": audit.NAN_T}
    return {"dataset": ds, "scene": scene, "image": name, "rotation_matrix": audit._fmt(R),
            "translation_vector": audit._fmt(-R @ c)}


def make_gt(sizes=(8, 8), n_out=2, seed=0):
    """GT rows and {image: (R, centre)} for scenes A, B, ... plus outliers."""
    rng = np.random.default_rng(seed)
    rows, poses = [], {}
    for s, n in zip("ABCD", sizes):
        for k in range(n):
            name = f"{s}{k:02d}.png"
            poses[name] = (rot(rng), rng.uniform(-3, 3, 3))
            rows.append(row(name, s, *poses[name]))
    rows += [row(f"o{k}.png", "outliers") for k in range(n_out)]
    return rows, poses


def thr_rows(gt):
    return [{"dataset": DS, "scene": s, "thresholds": THS} for s in sorted({r["scene"] for r in gt} - {"outliers"})]


def job(gt, user):
    return audit.run_job({"dataset": DS, "gt": gt, "user": user, "thr": thr_rows(gt), "diag": True})


def apply(gt, user, name, diag):
    rows, info = audit.COUNTERFACTUALS[name](gt, user, diag)
    assert sorted(r["image"] for r in rows) == sorted(r["image"] for r in gt)          # rows are never dropped
    res = job(gt, rows)
    assert res["diag"]["self_check"]
    return res, info, rows


def similarity(rng):
    s, Q, t0 = 2.7, rot(rng), np.array([5.0, -2.0, 1.0])
    return lambda R, c: (R @ Q.T, s * Q @ c + t0)


def test_perfect_submission_is_100():
    gt, _ = make_gt()
    res = job(gt, [dict(r) for r in gt])
    assert res["score"] == pytest.approx(100.0) and res["mAA"] == pytest.approx(100.0) and res["clustering"] == pytest.approx(100.0)
    d = res["diag"]
    assert d["self_check"]
    assert d["scenes"]["A"]["matched"] == "A" and d["scenes"]["A"]["registered_tp"] == 8
    assert all(c["share"] == 1.0 for c in d["scenes"]["B"]["cdf"])
    assert d["true_outliers"] == {"n": 2, "accepted": 0, "accepted_with_pose": 0}


def test_merged_scenes_cluster_and_splits():
    gt, poses = make_gt((8, 5), n_out=1)
    user = [row(r["image"], "outliers" if r["scene"] == "outliers" else "c0", *poses.get(r["image"], ())) for r in gt]
    user[-1] = row("o0.png", "c0", np.eye(3), np.zeros(3))                      # a true outlier accepted into the cluster
    res = job(gt, user)
    assert res["diag"]["self_check"]
    assert res["mAA"] == pytest.approx(100.0) and res["clustering"] < 70
    assert res["diag"]["scenes"]["A"]["matched"] == "c0" == res["diag"]["scenes"]["B"]["matched"]
    assert res["diag"]["true_outliers"]["accepted"] == 1
    assert res["diag"]["confusion"]["B"] == {"c0": 5}
    split, info, _ = apply(gt, user, "oracle_split", res["diag"])
    assert split["score"] == pytest.approx(100.0) and info["removed_true_outliers"] == 1 and info["clusters_after"] == 2
    drop, info, rows = apply(gt, user, "drop_wrong", res["diag"])
    assert info["removed_wrong_scene"] == 5 and info["removed_true_outliers"] == 1 and info["cluster_scene"] == {"c0": "A"}
    assert {r["scene"] for r in rows if r["image"].startswith("B")} == {"outliers"}
    assert drop["scenes" if "scenes" in drop else "diag"] is not None
    assert drop["diag"]["scenes"]["A"]["matched_cluster_size"] == 8


def test_gt_poses_fixes_bad_registration():
    gt, poses = make_gt()
    rng = np.random.default_rng(3)
    user = [dict(r) for r in gt]
    for k, r in enumerate(user):
        if r["scene"] == "A":
            user[k] = row(r["image"], "A", poses[r["image"]][0], rng.uniform(-30, 30, 3))
    res = job(gt, user)
    assert res["mAA"] < 80
    fixed, info, _ = apply(gt, user, "gt_poses", res["diag"])
    assert info["replaced"] == 16 and fixed["score"] == pytest.approx(100.0)
    same, info, rows = apply(gt, user, "fill_unregistered", res["diag"])
    assert info["added"] == 0 and audit._signature(rows) == audit._signature(user)


def test_fill_unregistered_uses_the_cluster_frame_or_a_new_cluster():
    gt, poses = make_gt()
    T = similarity(np.random.default_rng(5))
    user = []
    for r in gt:
        name = r["image"]
        if r["scene"] == "A" and int(name[1:3]) < 5:
            user.append(row(name, "c0", *T(*poses[name])))               # registered in a different frame
        else:
            user.append(row(name, "outliers"))
    res = job(gt, user)
    assert res["score"] < 60 and res["diag"]["scenes"]["B"]["matched"] is None
    filled, info, rows = apply(gt, user, "fill_unregistered", res["diag"])
    assert info["added"] == 11
    assert info["per_scene"]["A"]["mode"] == "matched_cluster" and info["per_scene"]["A"]["added"] == 3
    assert info["per_scene"]["B"]["mode"] == "new_cluster" and info["per_scene"]["B"]["added"] == 8
    assert filled["score"] == pytest.approx(100.0)
    assert [r for r in rows if r["image"] == "A00.png"] == [r for r in user if r["image"] == "A00.png"]       # untouched


def test_nonfinite_gt_is_skipped():
    gt, _ = make_gt()
    gt[0] = row(gt[0]["image"], "A")
    user = [row(r["image"], "outliers") for r in gt]
    res = job(gt, user)
    rows, info = audit.cf_fill_unregistered(gt, user, res["diag"])
    assert info["skipped_nonfinite_gt"] == 1 and info["added"] == 15
    assert rows[0]["scene"] == "outliers"


def test_align_rows():
    gt, _ = make_gt((4, 4), n_out=0)
    user = [dict(r) for r in gt[1:]] + [row("extra.png", "c")]
    rows, counts = audit.align_rows(gt, user)
    assert [r["image"] for r in rows] == [r["image"] for r in gt] and rows[0]["scene"] == "outliers"
    assert counts == {"rows_added": 1, "rows_dropped": 1, "duplicate_rows": 0}


def two_datasets(tmp_path):
    gt, poses = make_gt()
    gt2, _ = make_gt((6,), n_out=1, seed=1)
    gt2 = [{**r, "dataset": "two"} for r in gt2]
    thr = thr_rows(gt) + [{"dataset": "two", "scene": "A", "thresholds": THS}]
    user = [row(r["image"], "outliers" if r["scene"] == "outliers" else "c0", *poses.get(r["image"], ())) for r in gt] + [dict(r) for r in gt2]
    audit.write_rows(tmp_path / "gt.csv", gt + gt2, audit.COLUMNS)
    audit.write_rows(tmp_path / "user.csv", user, audit.COLUMNS)
    audit.write_rows(tmp_path / "thr.csv", thr, ["dataset", "scene", "thresholds"])
    return tmp_path / "gt.csv", tmp_path / "user.csv", tmp_path / "thr.csv"


def test_score_datasets_parallel_equals_the_metric(tmp_path):
    from imc.score import _metric

    g, u, t = two_datasets(tmp_path)
    one = audit.score_datasets_parallel(g, u, t, workers=1)
    two = audit.score_datasets_parallel(g, u, t, workers=2)
    _, (scores, _, _) = _metric().score(gt_csv=str(g), user_csv=str(u), thresholds_csv=str(t))       # unpatched metric
    assert set(one) == set(two) == {DS, "two"}
    for d in one:
        assert one[d]["score"] == pytest.approx(scores[d]) == pytest.approx(two[d]["score"])


def test_run_audit_writes_results(tmp_path):
    g, u, t = two_datasets(tmp_path)
    rep = audit.run_audit(g, u, t, tmp_path / "out", workers=2)
    assert rep["complete"] and not rep["not_run"]
    saved = json.loads((tmp_path / "out" / "audit.json").read_text(encoding="utf-8"))
    assert saved["datasets"][DS]["variants"]["oracle_split"]["score"] == pytest.approx(100.0)
    assert saved["datasets"]["two"]["variants"]["gt_poses"]["score"] == pytest.approx(100.0)
    md = (tmp_path / "out" / "audit.md").read_text(encoding="utf-8")
    assert "mean over 2 complete" in md and "failed self-checks: none" in md


def test_run_audit_deadline_leaves_jobs_listed(tmp_path):
    g, u, t = two_datasets(tmp_path)
    rep = audit.run_audit(g, u, t, tmp_path / "out", workers=1, soft_deadline=0.0)
    assert not rep["complete"] and sorted(rep["not_run"]) == ["syn/base", "two/base"]
