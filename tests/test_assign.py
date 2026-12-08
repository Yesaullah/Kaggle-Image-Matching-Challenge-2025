"""Tier 1: oracle writer test (labels only) and assignment rules."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imc.assign import models_to_assignment, rows_for_dataset, sample_rows
from imc.score import score_subset
from imc.submission import validate_submission, write_submission

DATA = Path(__file__).resolve().parent.parent / "data"
SAMPLE = DATA / "sample_submission.csv"


def _gt_assignment(dataset):
    lab = pd.read_csv(DATA / "train_labels.csv", dtype=str, keep_default_na=False)
    lab = lab[lab.dataset == dataset]
    asg = {}
    for r in lab.itertuples():
        if r.scene == "outliers":
            continue
        R = np.array([float(x) for x in r.rotation_matrix.split(";")]).reshape(3, 3)
        t = np.array([float(x) for x in r.translation_vector.split(";")])
        asg[r.image] = (r.scene, (R, t))
    return asg


@pytest.mark.parametrize("dataset", ["ETs", "stairs"])
def test_oracle_writer_scores_100(dataset, tmp_path):
    asg = _gt_assignment(dataset)
    rows = rows_for_dataset(sample_rows(dataset, SAMPLE), asg)
    out = tmp_path / "sub.csv"
    write_submission(rows, out)
    full = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
    others = full[full.dataset != dataset]
    pd.concat([pd.read_csv(out, dtype=str, keep_default_na=False), others]).to_csv(tmp_path / "full.csv", index=False)
    assert validate_submission(tmp_path / "full.csv", SAMPLE) == []
    df = score_subset(out, [dataset])
    assert df.loc[df.dataset == dataset, "score"].iloc[0] == pytest.approx(100.0, abs=0.01)


def test_dropping_images_lowers_score(tmp_path):
    asg = _gt_assignment("ETs")
    for k in sorted(asg)[:6]:
        del asg[k]
    out = tmp_path / "s.csv"
    write_submission(rows_for_dataset(sample_rows("ETs", SAMPLE), asg), out)
    df = score_subset(out, ["ETs"])
    assert df.loc[df.dataset == "ETs", "score"].iloc[0] < 95


def _m(*names):
    return {n: (np.eye(3), np.zeros(3)) for n in names}


def test_largest_model_wins_shared_images():
    big, small = _m("a", "b", "c", "d"), _m("d", "e", "f")
    big["d"] = (np.eye(3), np.ones(3))
    asg = models_to_assignment([small, big], min_model_size=2)
    assert asg["d"][0] == "cluster0" and np.allclose(asg["d"][1][1], 1)       # pose taken from the big model
    assert asg["e"][0] == "cluster1" and asg["a"][0] == "cluster0"


def test_small_models_dropped_to_outliers():
    asg = models_to_assignment([_m("a", "b", "c"), _m("x", "y")], min_model_size=3)
    assert set(asg) == {"a", "b", "c"}
    # a model shrunk below the minimum by deduplication is dropped too
    asg = models_to_assignment([_m("a", "b", "c", "d"), _m("c", "d", "e")], min_model_size=3)
    assert set(asg) == {"a", "b", "c", "d"}


def test_empty_models_all_outliers():
    rows = rows_for_dataset(sample_rows("ETs", SAMPLE), {})
    assert rows and all(r["scene"] == "outliers" for r in rows)
