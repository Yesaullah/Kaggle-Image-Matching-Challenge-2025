import time

import pandas as pd
import pytest

from imc import matching
from imc.config import load_config
from imc.m6_stage import run_stage
from imc.pipeline import prepare_all
from imc.submission import validate_submission
from tests.worker_stubs import make_spec

pytest.importorskip("pycolmap")


def test_stage_never_raises_and_writes_valid_rows(tmp_path):
    cfg = load_config("configs/default.yaml")
    cfg["pipeline"]["workers"].update(chunk_images=3, chunk_pairs=4)
    cfg["pipeline"]["pairs"].update(match_budget_s=100, pairs_per_s=1, derate=0.5, k_min=3)
    cfg["pipeline"]["n_cheap"] = 40
    specs = {"A": make_spec(tmp_path / "imgs", "A", 6, seed=1), "B": make_spec(tmp_path / "imgs", "B", 4, seed=2)}
    handles = prepare_all(specs, cfg, "imc.workers:StubExtractor", {"n_kp": 60, "glob_dim": 16, "desc_shape": (4, 8, 8)},
                          devices=[None], cache_root=tmp_path / "cache")
    matching.match_all(handles, cfg, backend="stub", devices=[None])
    out = run_stage(handles, cfg["colmap"], tmp_path / "m6", 0.0, time.time() + 600, 120)
    assert set(out["folders"]) == {"A", "B"} and out["order"] == ["B", "A"]
    assert all("status" in v for v in out["folders"].values())
    rows = pd.read_csv(out["csv"], dtype=str, keep_default_na=False)
    assert len(rows) == 10 and set(rows.dataset) == {"A", "B"}
    # time cap already passed: everything skipped, still a complete CSV of outliers
    skip = run_stage(handles, cfg["colmap"], tmp_path / "m6b", 0.0, time.time() + 10, 120)
    assert all(v["status"] == "skipped_time" for v in skip["folders"].values())
    assert set(pd.read_csv(skip["csv"], dtype=str).scene) == {"outliers"}
