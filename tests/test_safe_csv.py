import csv
import os
from pathlib import Path

import pytest

from imc import safe_csv
from imc.assign import sample_rows
from imc.safe_csv import SafeSubmission, write_atomic
from imc.submission import HEADER, NAN_R, NAN_T, validate_submission

REAL = Path("data/sample_submission.csv")
GOOD_R = ";".join(["1", "0", "0", "0", "1", "0", "0", "0", "1"])
GOOD_T = "0.1;0.2;0.3"


@pytest.fixture()
def sample(tmp_path):
    if REAL.exists():
        return REAL
    p = tmp_path / "sample.csv"
    rows = [{"image_id": f"{d}_{i}.png_public", "dataset": d, "scene": "cluster0", "image": f"{i}.png",
             "rotation_matrix": GOOD_R, "translation_vector": GOOD_T} for d in ("A", "B") for i in range(6)]
    write_atomic(rows, p)
    return p


def ok_rows(sample, ds, n_reg=None):
    out = []
    for k, r in enumerate(sample_rows(ds, sample)):
        reg = n_reg is None or k < n_reg
        out.append({"image_id": r["image_id"], "dataset": ds, "scene": "cluster0" if reg else "outliers",
                    "image": r["image"], "rotation_matrix": GOOD_R if reg else NAN_R,
                    "translation_vector": GOOD_T if reg else NAN_T})
    return out


def test_fallback_valid_at_t0(sample, tmp_path):
    out = tmp_path / "submission.csv"
    s = SafeSubmission(sample, out)
    assert validate_submission(out, sample) == []
    assert all(s.registered(d) == 0 for d in s.datasets())


def test_replace_valid_folder(sample, tmp_path):
    out = tmp_path / "submission.csv"
    s = SafeSubmission(sample, out)
    ds = s.datasets()[0]
    assert s.replace_folder(ds, ok_rows(sample, ds))
    assert validate_submission(out, sample) == []
    assert s.registered(ds) == len(sample_rows(ds, sample))
    bak = out.with_name("submission.csv.bak")
    assert bak.exists() and validate_submission(bak, sample) == []


def test_invalid_rejected_old_kept(sample, tmp_path):
    out = tmp_path / "submission.csv"
    s = SafeSubmission(sample, out)
    ds = s.datasets()[0]
    before = out.read_bytes()
    bad = ok_rows(sample, ds)
    bad[0]["rotation_matrix"] = "1;2;3"
    assert not s.replace_folder(ds, bad)
    assert not s.replace_folder(ds, ok_rows(sample, ds)[:-1])    # missing id
    assert not s.replace_folder("nope", [])
    assert out.read_bytes() == before
    assert s.registered(ds) == 0


def test_worse_rejected_unless_allowed(sample, tmp_path):
    out = tmp_path / "submission.csv"
    s = SafeSubmission(sample, out)
    ds = s.datasets()[0]
    n = len(sample_rows(ds, sample))
    assert s.replace_folder(ds, ok_rows(sample, ds, n_reg=3))
    assert not s.replace_folder(ds, ok_rows(sample, ds, n_reg=2))
    assert s.registered(ds) == 3
    assert s.replace_folder(ds, ok_rows(sample, ds, n_reg=n))    # better is fine
    s2 = SafeSubmission(sample, tmp_path / "o2.csv", allow_worse=True)
    assert s2.replace_folder(ds, ok_rows(sample, ds, n_reg=3))
    assert s2.replace_folder(ds, ok_rows(sample, ds, n_reg=1))
    assert s2.registered(ds) == 1


def test_crash_between_temp_and_replace(sample, tmp_path, monkeypatch):
    out = tmp_path / "submission.csv"
    s = SafeSubmission(sample, out)
    ds = s.datasets()[0]
    assert s.replace_folder(ds, ok_rows(sample, ds, n_reg=3))
    before = out.read_bytes()
    real = os.replace
    hit = []

    def boom(a, b):
        if Path(b) == out:
            hit.append(1)
            raise OSError("simulated crash")
        return real(a, b)

    monkeypatch.setattr(safe_csv.os, "replace", boom)
    assert not s.replace_folder(ds, ok_rows(sample, ds))
    assert hit
    assert out.read_bytes() == before
    assert validate_submission(out, sample) == []
    assert s.registered(ds) == 3                                 # memory untouched
    assert not list(tmp_path.glob("*.cand"))
    with pytest.raises(OSError):                                 # crash inside write_atomic itself
        write_atomic(ok_rows(sample, ds), out)
    assert out.read_bytes() == before and not list(tmp_path.glob("*.tmp"))


def test_finalize_prefers_newest_memory_state(sample, tmp_path):
    out = tmp_path / "submission.csv"
    s = SafeSubmission(sample, out)
    ds = s.datasets()[0]
    assert s.replace_folder(ds, ok_rows(sample, ds, n_reg=2))
    assert s.replace_folder(ds, ok_rows(sample, ds, n_reg=4))    # bak holds the 2-registered state
    out.write_text("garbage\n")
    assert s.finalize()
    assert validate_submission(out, sample) == []
    assert s.registered(ds) == 4


def test_finalize_restores_bak(sample, tmp_path, monkeypatch):
    out = tmp_path / "submission.csv"
    s = SafeSubmission(sample, out)
    ds = s.datasets()[0]
    assert s.replace_folder(ds, ok_rows(sample, ds, n_reg=2))
    assert s.replace_folder(ds, ok_rows(sample, ds, n_reg=4))    # bak now holds the 2-registered state
    out.write_text("garbage\n")
    real = safe_csv.write_atomic
    calls = []

    def flaky(rows, path):                                       # the in-memory rewrite fails once
        calls.append(1)
        if len(calls) == 1:
            raise OSError("disk hiccup")
        return real(rows, path)

    monkeypatch.setattr(safe_csv, "write_atomic", flaky)
    assert s.finalize()
    assert validate_submission(out, sample) == []
    assert s.registered(ds) == 2


def test_finalize_falls_back_to_outliers(sample, tmp_path, monkeypatch):
    out = tmp_path / "submission.csv"
    s = SafeSubmission(sample, out)
    ds = s.datasets()[0]
    assert s.replace_folder(ds, ok_rows(sample, ds))
    out.write_text("garbage\n")
    out.with_name("submission.csv.bak").write_text("also garbage\n")
    real = safe_csv.write_atomic

    def no_registered(rows, path):                               # any write with real poses fails
        if any(r["scene"] != "outliers" for r in rows):
            raise OSError("simulated")
        return real(rows, path)

    monkeypatch.setattr(safe_csv, "write_atomic", no_registered)
    assert s.finalize()
    assert validate_submission(out, sample) == []
    assert s.registered(ds) == 0
    with open(out, newline="") as f:
        assert next(csv.reader(f)) == HEADER
