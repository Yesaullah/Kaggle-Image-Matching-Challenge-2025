"""Toy checks of the scorer wrapper, the validator and the metric's association rule.

Needs data/train_labels.csv and data/sample_submission.csv (private; downloaded with the Kaggle CLI).
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from imc.score import score_files, score_subset
from imc.submission import (NAN_R, NAN_T, image_id, rows_from_labels, validate_submission, write_submission)

DATA = Path(__file__).resolve().parent.parent / "data"
SAMPLE = DATA / "sample_submission.csv"
pytestmark = pytest.mark.skipif(not (DATA / "train_labels.csv").exists(), reason="training labels not downloaded")


@pytest.fixture(scope="module")
def labels():
    return pd.read_csv(DATA / "train_labels.csv", dtype=str, keep_default_na=False)


def _score(rows, tmp_path, datasets):
    p = tmp_path / "s.csv"
    write_submission(rows, p)
    return score_subset(p, datasets)


def test_perfect_submission_scores_100(labels, tmp_path):
    for ds in ["ETs", "stairs"]:
        df = _score(rows_from_labels(labels[labels.dataset == ds]), tmp_path, [ds])
        assert df.loc[df.dataset == ds, "score"].iloc[0] == pytest.approx(100.0)
        assert df.loc[df.dataset == "MEAN", "score"].iloc[0] == pytest.approx(100.0)


def test_all_outliers_scores_zero(labels, tmp_path):
    rows = [dict(r, scene="outliers", rotation_matrix=NAN_R, translation_vector=NAN_T)
            for r in rows_from_labels(labels[labels.dataset == "ETs"])]
    df = _score(rows, tmp_path, ["ETs"])
    assert df.loc[0, "score"] == 0.0 and df.loc[0, "mAA"] == 0.0


def test_shuffled_labels_score_near_zero(labels, tmp_path):
    rows = rows_from_labels(labels[labels.dataset == "stairs"])
    rng = random.Random(0)
    payload = [(r["scene"], r["rotation_matrix"], r["translation_vector"]) for r in rows]
    rng.shuffle(payload)
    shuffled = [dict(r, scene=s, rotation_matrix=R, translation_vector=t) for r, (s, R, t) in zip(rows, payload)]
    df = _score(shuffled, tmp_path, ["stairs"])
    assert df.loc[0, "score"] < 15.0


def test_unknown_dataset_gt_ids_use_sample_convention(labels):
    s = pd.read_csv(SAMPLE, dtype=str)
    ids = {image_id(r.dataset, r.image) for r in labels.itertuples()}
    assert ids == set(s.image_id)


# ---------- validator ----------

@pytest.fixture(scope="module")
def good_rows(labels):
    return rows_from_labels(labels)


def _errs(rows, tmp_path, header=None):
    p = tmp_path / "v.csv"
    write_submission(rows, p)
    if header:
        txt = p.read_text().split("\n", 1)
        p.write_text(header + "\n" + txt[1])
    return validate_submission(p, SAMPLE)


def test_validator_accepts_full_gt_copy(good_rows, tmp_path):
    assert _errs(good_rows, tmp_path) == []


def test_validator_accepts_sample_itself():
    assert validate_submission(SAMPLE, SAMPLE) == []


@pytest.mark.parametrize("case", ["header", "missing", "duplicate", "unknown", "r8", "t4", "comma", "partial_nan",
                                  "outlier_with_pose", "non_numeric", "inf"])
def test_validator_rejects(good_rows, tmp_path, case):
    rows = [dict(r) for r in good_rows]
    header = None
    if case == "header":
        header = "dataset,scene,image,rotation_matrix,translation_vector"
    elif case == "missing":
        rows = rows[:-1]
    elif case == "duplicate":
        rows.append(dict(rows[0]))
    elif case == "unknown":
        rows[0]["image_id"] = "bogus_id"
    elif case == "r8":
        rows[0]["rotation_matrix"] = ";".join(["1"] * 8)
    elif case == "t4":
        rows[0]["translation_vector"] = ";".join(["1"] * 4)
    elif case == "comma":
        rows[0]["translation_vector"] = "1,2,3"
    elif case == "partial_nan":
        rows[0]["rotation_matrix"] = "nan;" + ";".join(["1"] * 8)
    elif case == "outlier_with_pose":
        rows[0]["scene"] = "outliers"
    elif case == "non_numeric":
        rows[0]["translation_vector"] = "a;b;c"
    elif case == "inf":
        rows[0]["translation_vector"] = "inf;0;0"
    errs = _errs(rows, tmp_path, header)
    assert errs, case
    assert all(isinstance(e, str) and e for e in errs)


def test_validator_empty_file(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("")
    assert validate_submission(p, SAMPLE) == ["file is empty"]


# ---------- association rule ----------

def _pose(rng):
    R = Rotation.random(random_state=rng).as_matrix()
    t = rng.normal(size=3)
    return R, t


def _fmt(R, t):
    return ";".join(f"{x:.9f}" for x in R.ravel()), ";".join(f"{x:.9f}" for x in t)


def test_association_rule_overlap_is_primary_key(tmp_path):
    """GT scene S has 9 images. User cluster X holds 4 of them with perfect poses (overlap 4, mAA>0).
    User cluster Y holds the other 5 with garbage poses (overlap 5, mAA=0).
    Page reading (max mAA first) picks X; metric.py's np.lexsort((-mAA, -overlap)) picks Y.
    (The mAA pair (0.9, 0.2) of the task text cannot be built: with to_dec=3, overlap 4 in a 9-image
    scene gives at most 1/6.)"""
    rng = np.random.default_rng(1)
    gt, X, Y = [], [], []
    for i in range(9):
        R, t = _pose(rng)
        name = f"img{i}.png"
        r, tt = _fmt(R, t)
        gt.append(("d", "S", name, r, tt))
        if i < 4:
            X.append(("d", "X", name, r, tt))
        else:
            R2, t2 = _pose(rng)
            r2, tt2 = _fmt(R2, t2 * 50)
            Y.append(("d", "Y", name, r2, tt2))
    cols = ["dataset", "scene", "image", "rotation_matrix", "translation_vector"]
    pd.DataFrame(gt, columns=cols).to_csv(tmp_path / "gt.csv", index=False)
    pd.DataFrame(X + Y, columns=cols).to_csv(tmp_path / "u.csv", index=False)
    (tmp_path / "t.csv").write_text("dataset,scene,thresholds\nd,S,0.01;0.02;0.05;0.1;0.25;0.5\n")
    df = score_files(tmp_path / "gt.csv", tmp_path / "u.csv", tmp_path / "t.csv")
    row = df.iloc[0]
    # Y chosen: mAA 0, clustering 5/5. X chosen would give mAA>0.
    assert row.mAA == 0.0 and row.clustering == pytest.approx(100.0)
