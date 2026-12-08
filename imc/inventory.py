"""Dataset inventory from train_labels.csv, train_thresholds.csv and the competition file list.

Landmark / source-group map. `landmark` groups scenes that show the same physical place; use it for
group-wise splits so no landmark appears in both train and validation. Evidence for the one merge
(dioscuri): imc2023_heritage/dioscuri and imc2024_dioscuri_baalshamin/dioscuri hold 8 files with identical
names AND identical byte sizes (same images), with poses in different coordinate frames.
`family` is the coarser origin of the data (also a candidate split unit).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# dataset folder -> family (origin of the images)
FAMILY = {
    "ETs": "ets", "amy_gardens": "amy", "fbk_vineyard": "fbk", "stairs": "stairs",
    "imc2023_haiper": "imc2023", "imc2023_heritage": "imc2023",
    "imc2023_theather_imc2024_church": "imc2023_2024", "imc2024_dioscuri_baalshamin": "imc2024",
    "imc2024_lizard_pond": "imc2024",
    "pt_brandenburg_british_buckingham": "phototourism", "pt_piazzasanmarco_grandplace": "phototourism",
    "pt_sacrecoeur_trevi_tajmahal": "phototourism", "pt_stpeters_stpauls": "phototourism",
}
# (dataset, scene) -> landmark, when it differs from the default "<dataset>/<scene>"
LANDMARK_OVERRIDE = {
    ("imc2023_heritage", "dioscuri"): "dioscuri",
    ("imc2024_dioscuri_baalshamin", "dioscuri"): "dioscuri",
}


def landmark_of(dataset: str, scene: str) -> str:
    if scene == "outliers":
        return "outliers"
    return LANDMARK_OVERRIDE.get((dataset, scene), f"{dataset}/{scene}")


def count_images(file_list: list[dict]) -> pd.DataFrame:
    """Images per (split, dataset) from the Kaggle file list."""
    rows = []
    for f in file_list:
        parts = f["name"].split("/")
        if len(parts) == 3 and parts[2].lower().endswith((".png", ".jpg", ".jpeg")):
            rows.append((parts[0], parts[1]))
    df = pd.DataFrame(rows, columns=["split", "dataset"])
    return df.groupby(["split", "dataset"]).size().unstack("split", fill_value=0).add_suffix("_images")


def build_inventory(labels: pd.DataFrame, thresholds: pd.DataFrame, file_list: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per_scene, per_dataset) tables."""
    lab = labels.copy()
    lab["finite"] = ~lab["rotation_matrix"].str.contains("nan") & ~lab["translation_vector"].str.contains("nan")
    th = thresholds.set_index(["dataset", "scene"])["thresholds"]
    g = lab.groupby(["dataset", "scene"]).agg(n_images=("image", "size"), n_finite_pose=("finite", "sum")).reset_index()
    g["landmark"] = [landmark_of(d, s) for d, s in zip(g.dataset, g.scene)]
    g["family"] = g.dataset.map(FAMILY)
    g["thresholds"] = [th.get((d, s), "") for d, s in zip(g.dataset, g.scene)]
    counts = count_images(file_list)
    ds = lab.groupby("dataset").agg(n_labels=("image", "size"), n_finite_pose=("finite", "sum")).reset_index()
    sc = g[g.scene != "outliers"].groupby("dataset").size().rename("n_scenes")
    out = g[g.scene == "outliers"].groupby("dataset")["n_images"].sum().rename("n_outliers")
    ds = ds.merge(sc, on="dataset", how="left").merge(out, on="dataset", how="left").merge(counts, on="dataset", how="left")
    ds["n_outliers"] = ds["n_outliers"].fillna(0).astype(int)
    ds["finite_coverage"] = (ds.n_finite_pose / ds.n_labels).round(3)
    ds["family"] = ds.dataset.map(FAMILY)
    ds["train_images_match_labels"] = ds.train_images == ds.n_labels
    return g, ds


def main() -> None:
    labels = pd.read_csv(DATA / "train_labels.csv")
    thresholds = pd.read_csv(DATA / "train_thresholds.csv")
    file_list = json.loads((DATA / "file_list.json").read_text(encoding="utf-8"))
    scenes, datasets = build_inventory(labels, thresholds, file_list)
    scenes.to_csv(DATA / "inventory_scenes.csv", index=False)
    datasets.to_csv(DATA / "inventory_datasets.csv", index=False)
    pd.set_option("display.width", 250)
    print(datasets.drop(columns=["family"]).to_string(index=False))
    print(f"\nTotal labels {datasets.n_labels.sum()}, finite {datasets.n_finite_pose.sum()}, outliers {datasets.n_outliers.sum()}")
    print(f"Landmark groups: {scenes[scenes.landmark != 'outliers'].landmark.nunique()}")


if __name__ == "__main__":
    main()
