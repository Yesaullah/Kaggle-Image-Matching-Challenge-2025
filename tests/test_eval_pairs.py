"""scripts/eval_pairs.py on a synthetic cache built with the imc.cache writers (no torch)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_pairs as ep  # noqa: E402
from imc import cache  # noqa: E402

CFG = {"pipeline": {"pairs": {"match_budget_s": 1000, "pairs_per_s": 1.0, "derate": 1.0, "k_min": 3, "twohop_frac": 0.1}}}


def make_cache(tmp_path, with_dino=False):
    rng = np.random.default_rng(0)
    root, rows, dino = tmp_path / "m4cache", [], {}
    base = rng.normal(size=(3, 8, 4, 4)).astype(np.float32)           # one pattern per scene
    spec = {"A": [("s1", 6), ("s2", 6), ("outliers", 2)], "B": [("t1", 5), ("t2", 1)]}
    for ds, scenes in spec.items():
        names, maps = [], []
        for si, (sc, cnt) in enumerate(scenes):
            for k in range(cnt):
                name = f"{sc}_{k:02d}.jpg"
                names.append(name)
                rows.append({"dataset": ds, "scene": sc, "image": name, "rotation_matrix": "", "translation_vector": ""})
                m = base[si % 3] + 0.05 * rng.normal(size=(8, 4, 4)) if sc != "outliers" else rng.normal(size=(8, 4, 4))
                maps.append(m.astype(np.float32))
                dino[f"{ds}/{name}"] = (np.eye(16)[si * 4 + k % 4] + 0.01 * rng.normal(size=16)).astype(np.float32)
        order = sorted(range(len(names)), key=lambda i: names[i])      # manifest order = sorted names
        folder = cache.folder_dir(root, ds, "fp0123")
        for new, old in enumerate(order):
            cache.write_descriptors(folder, new, maps[old])
            g = np.maximum(maps[old], 1e-6)
            cache.write_global(folder, new, np.power(np.power(g, 3).mean(axis=(1, 2)), 1 / 3))
            cache.write_keypoints(folder, new, np.zeros((3, 2), np.float32), np.ones(3, np.float32))
        cache.write_manifest(folder, {"dataset": ds, "images": [names[i] for i in order], "status": ["ok"] * len(names),
                                      "sizes": {}, "n_keypoints": [3] * len(names)})
    labels = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(labels, index=False)
    dino_path = None
    if with_dino:
        dino_path = tmp_path / "dino.npz"
        np.savez(dino_path, **dino)
    return root, labels, dino_path


def test_find_folders_picks_dir_with_manifest(tmp_path):
    root, _, _ = make_cache(tmp_path)
    (root / "A" / "stale").mkdir()                                       # fingerprint dir without a manifest is ignored
    found = ep.find_folders(root)
    assert set(found) == {"A", "B"} and found["A"].name == "fp0123"


def test_metrics_known_graph():
    from imc.pairs import PairList
    # scenes: 0,1,2 in s1; 3,4 in s2; 5 outlier. Pairs: 0-1 (same), 3-4 (same), 2-3 (cross), 0-5 (outlier)
    pl = PairList(np.array([0, 3, 2, 0], np.uint32), np.array([1, 4, 3, 5], np.uint32), np.ones(4, np.float32),
                  np.ones(4, np.uint8), np.ones(4, np.float32))
    m = ep.metrics(pl, ["s1", "s1", "s1", "s2", "s2", "outliers"], 6)
    assert m["comp_deficit"] == 1            # s1 splits into {0,1},{2}; s2 is connected
    assert m["isolated"] == 1                # image 2 has no same-scene neighbour
    assert m["precision"] == 0.5 and m["outlier_share"] == 0.25
    assert m["scene_links_needed"] == 3 and abs(m["scene_connectivity"] - 2 / 3) < 1e-9


def test_evaluate_and_report(tmp_path):
    root, labels, dino = make_cache(tmp_path, with_dino=True)
    res = ep.evaluate(root, labels, CFG, dino)
    assert list(res["scopes"]) == ["all"]
    res = {**res, **res["scopes"]["all"]}
    assert list(res["descriptors"]) == ["flex_gem_clamp", "flex_gem_posneg", "flex_mean", "dinov2"]
    for kind, pol in res["descriptors"].items():
        assert set(pol) == {"budget", "k10", "k20", "k30", "k50"}
        b = pol["budget"]
        # budget is huge: every folder is exhaustive, so GT scenes are fully connected and precision is the share of same-scene pairs
        assert b["exhaustive"] == ["A", "B"]
        assert b["overall"]["comp_deficit"] == 0 and b["overall"]["isolated"] == 0
        assert b["per_folder"]["A"]["pairs"] == 14 * 13 // 2
    a = res["descriptors"]["flex_gem_posneg"]["budget"]["per_folder"]["A"]
    assert abs(a["outlier_share"] - (91 - 12 * 11 // 2) / 91) < 1e-9
    md = ep.to_markdown({"cache_root": "x", "p_max_full": 1, "k_min": 3, "twohop_frac": 0.1, "scopes": {"all": res}})
    assert "| flex_gem_clamp | budget |" in md and "per folder: dinov2" in md


def test_cli_writes_outputs(tmp_path):
    root, labels, dino = make_cache(tmp_path, with_dino=True)
    out = tmp_path / "out" / "eval.md"
    cfgfile = tmp_path / "cfg.yaml"
    cfgfile.write_text("pipeline:\n  pairs: {match_budget_s: 1000, pairs_per_s: 1.0, derate: 1.0, k_min: 3, twohop_frac: 0.1}\n")
    assert ep.main(["--cache-root", str(root), "--labels", str(labels), "--dinov2", str(dino), "--config", str(cfgfile), "--out", str(out)]) == 0
    assert out.is_file() and out.with_suffix(".json").is_file()


def test_fixed_k_is_selective(tmp_path):
    root, labels, _ = make_cache(tmp_path)
    cfg = {"pipeline": {"pairs": {"match_budget_s": 1000, "pairs_per_s": 1.0, "derate": 1.0, "k_min": 3, "twohop_frac": 0.0}}}
    res = ep.evaluate(root, labels, cfg)
    # k=10 on folder A (14 images): s1 and s2 each have 5 same-scene neighbours, so kNN at 10 adds outliers/cross-scene pairs;
    # the comp_deficit must still be 0 and the pairs below exhaustive only if n-1 > k (13 > 10)
    k10 = res["scopes"]["all"]["descriptors"]["flex_gem_clamp"]["k10"]["per_folder"]["A"]
    assert k10["comp_deficit"] == 0 and k10["pairs"] < 91


def test_dinov2_subset_scope_compares_on_same_folders(tmp_path):
    root, labels, dino = make_cache(tmp_path, with_dino=True)
    with np.load(dino) as z:
        keep = {k: z[k] for k in z.files if not k.startswith("B/")}      # DINOv2 covers folder A only
    np.savez(dino, **keep)
    res = ep.evaluate(root, labels, CFG, dino)
    assert list(res["scopes"]) == ["all", "dinov2_covered"]
    assert "dinov2" not in res["scopes"]["all"]["descriptors"]
    sub = res["scopes"]["dinov2_covered"]
    assert list(sub["folders"]) == ["A"] and set(sub["descriptors"]) == {"flex_gem_clamp", "flex_gem_posneg", "flex_mean", "dinov2"}
    assert sub["p_max"] == round(1000 * 14 / 20)                          # budget scaled by image share
