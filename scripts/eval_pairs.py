"""Pair-policy evaluation (plan Verification 4): local, CPU, uses ground truth. No torch needed.

python scripts/eval_pairs.py --cache-root <m4cache> [--labels data/train_labels.csv] [--dinov2 build/m4/dinov2_globals.npz]
                             [--out build/m4/eval_pairs.md] [--config configs/default.yaml]

Descriptors, from the stored FlexGlue descriptor maps (or a DINOv2 file, npz: "<dataset>/<image>" -> vector):
  flex_gem_clamp   the stored `glob` files (GeM p=3 of clamp(x, eps); drops the negative half of the signed maps)
  flex_gem_posneg  GeM p=3 of relu(x) and relu(-x), concatenated, L2
  flex_mean        mean over H, W per channel, L2
  dinov2           CLS + mean patch token (scripts/dinov2_globals.py)
Policies: "budget" (global solver, k* from the config budget) and fixed per-image degree k in FIXED_K,
all with the default two-hop reserve. Per folder and overall:
  comp_deficit      sum over GT scenes (>= 2 images, not 'outliers') of (connected components of the same-scene subgraph - 1)
  scene_connectivity 1 - comp_deficit / sum(images in scene - 1)   (1.0 = every GT scene is one component)
  isolated          non-outlier images in scenes of >= 2 images with no same-scene neighbour
  precision         share of pairs whose two images are in the same GT scene
  outlier_share     share of pairs touching a GT outlier image
  pairs_per_image, pairs, k* (budget policy)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imc import cache  # noqa: E402
from imc.config import load_config  # noqa: E402
from imc.pairs import _Folder, p_max_from_cfg, solve_budget  # noqa: E402
from imc.retrieval import cosine_sim, l2_normalize  # noqa: E402

FIXED_K = (10, 20, 30, 50)
EPS = 1e-6


def find_folders(root: Path) -> dict[str, Path]:
    """{dataset: fingerprint dir}: the newest fingerprint dir holding a manifest.json."""
    out = {}
    for ds in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        cands = [f for f in ds.iterdir() if (f / "manifest.json").is_file()]
        if cands:
            out[ds.name] = max(cands, key=lambda f: (f / "manifest.json").stat().st_mtime)
    return out


def map_descriptors(folder: Path, n: int, p: float = 3.0) -> dict[str, np.ndarray]:
    """From the stored maps: clamp-GeM, posneg-GeM and mean-pool descriptors, (n, D), L2-normalised. Missing maps give zeros."""
    clamp, posneg, mean = [], [], []
    stored = cache.load_globals(folder, n)
    for i in range(n):
        if (folder / "desc" / f"{i:05d}.npy").is_file():
            f = np.asarray(cache.load_descriptor(folder, i), np.float32)

            def gem(x):
                return np.power(np.power(np.maximum(x, EPS), p).mean(axis=(1, 2)), 1.0 / p)

            clamp.append(stored[i] if stored[i] is not None else l2_normalize(gem(f)))
            posneg.append(l2_normalize(np.concatenate([gem(f), gem(-f)])))
            mean.append(l2_normalize(f.mean(axis=(1, 2))))
        else:
            clamp.append(stored[i] if stored[i] is not None else None)
            posneg.append(None)
            mean.append(None)

    def stack(rows):
        dim = next((len(r) for r in rows if r is not None), 1)
        return np.stack([r if r is not None else np.zeros(dim, np.float32) for r in rows]).astype(np.float32) if n else np.zeros((0, dim), np.float32)

    return {"flex_gem_clamp": stack(clamp), "flex_gem_posneg": stack(posneg), "flex_mean": stack(mean)}


def scene_labels(df: pd.DataFrame, dataset: str, names: list[str]) -> list[str | None]:
    m = dict(zip(df[df.dataset == dataset].image.astype(str), df[df.dataset == dataset].scene.astype(str)))
    return [m.get(n) for n in names]


def metrics(pl, scenes: list, n: int) -> dict:
    """GT metrics of one pair list for one folder."""
    i, j = np.asarray(pl.i, np.int64), np.asarray(pl.j, np.int64)
    sc = np.array([s if s is not None else f"?{k}" for k, s in enumerate(scenes)], dtype=object)
    out_mask = np.array([s == "outliers" for s in sc])
    same = (sc[i] == sc[j]) & ~out_mask[i] if len(i) else np.zeros(0, bool)
    touches = out_mask[i] | out_mask[j] if len(i) else np.zeros(0, bool)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    deg_same = np.zeros(n, np.int64)
    for a, b in zip(i[same].tolist(), j[same].tolist()):
        parent[find(a)] = find(b)
        deg_same[a] += 1
        deg_same[b] += 1
    members: dict = {}
    for k, s in enumerate(sc):
        if s != "outliers" and not str(s).startswith("?"):
            members.setdefault(s, []).append(k)
    deficit = need = isolated = 0
    for s, idx in members.items():
        if len(idx) < 2:
            continue
        comps = len({find(k) for k in idx})
        deficit += comps - 1
        need += len(idx) - 1
        isolated += int((deg_same[idx] == 0).sum())
    P = len(i)
    return {"images": n, "pairs": P, "pairs_per_image": P / n if n else 0.0, "comp_deficit": deficit, "scene_links_needed": need,
            "scene_connectivity": 1.0 - deficit / need if need else 1.0, "isolated": isolated,
            "precision": float(same.mean()) if P else 0.0, "outlier_share": float(touches.mean()) if P else 0.0}


def evaluate(root, labels, cfg, dinov2=None, p=3.0) -> dict:
    """Scopes: "all" = every folder in the cache (FlexGlue descriptors only, plus DINOv2 when it covers all);
    "dinov2_covered" = only the folders the DINOv2 file fully covers, with ALL descriptors and a budget scaled by image share,
    so that FlexGlue and DINOv2 are always compared on the same folders."""
    pc = cfg.get("pipeline", cfg)
    pp = pc["pairs"]
    k_min, tw = int(pp["k_min"]), float(pp["twohop_frac"])
    p_max = p_max_from_cfg(cfg)
    df = pd.read_csv(labels, usecols=["dataset", "scene", "image"])
    folders = find_folders(Path(root))
    if not folders:
        raise SystemExit(f"no manifest.json under {root}")
    desc, scenes, failed, names_of = {}, {}, {}, {}
    dino = None
    if dinov2:
        with np.load(dinov2) as z:
            dino = {k: z[k] for k in z.files}
    for ds, f in folders.items():
        m = cache.read_manifest(f)
        names = list(m["images"])
        names_of[ds] = names
        scenes[ds] = scene_labels(df, ds, names)
        failed[ds] = [k for k, st in enumerate(m["status"]) if st != "ok"]
        desc[ds] = map_descriptors(f, len(names), p)
        if dino is not None:
            rows = [dino.get(f"{ds}/{x}") for x in names]
            if all(r is not None for r in rows):
                desc[ds]["dinov2"] = np.stack(rows).astype(np.float32)
    n_all = sum(len(v) for v in names_of.values())

    def run_scope(ds_list):
        share = sum(len(names_of[d]) for d in ds_list) / n_all
        pm = int(round(p_max * share))
        out = {"folders": {d: len(names_of[d]) for d in ds_list}, "p_max": pm, "descriptors": {}}
        for kind in ("flex_gem_clamp", "flex_gem_posneg", "flex_mean", "dinov2"):
            if not all(kind in desc[d] and desc[d][kind].any() for d in ds_list):
                continue                                  # absent, or all-zero (maps not stored): not a real descriptor
            sims = {ds: cosine_sim(desc[ds][kind]) for ds in ds_list}
            k_star, plist, info = solve_budget(sims, pm, k_min, tw, {d: failed[d] for d in ds_list})
            pol = {"budget": {"k_star": k_star, "overrun": info["overrun"], "exhaustive": info["exhaustive"],
                              "per_folder": {ds: metrics(plist[ds], scenes[ds], len(names_of[ds])) for ds in ds_list}}}
            for k in FIXED_K:
                pol[f"k{k}"] = {"k_star": k, "per_folder": {ds: metrics(_Folder(sims[ds], failed[ds]).pairs(k, k_min, tw), scenes[ds],
                                                                          len(names_of[ds])) for ds in ds_list}}
            for d in pol.values():
                d["overall"] = overall(d["per_folder"])
            out["descriptors"][kind] = pol
        return out

    result = {"cache_root": str(root), "k_min": k_min, "twohop_frac": tw, "p_max_full": p_max, "scopes": {"all": run_scope(list(folders))}}
    covered = [d for d in folders if "dinov2" in desc[d]]
    if dino is not None and covered and len(covered) < len(folders):
        result["scopes"]["dinov2_covered"] = run_scope(covered)
    return result


def overall(per: dict) -> dict:
    v = list(per.values())
    need = sum(x["scene_links_needed"] for x in v)
    return {"pairs": sum(x["pairs"] for x in v), "images": sum(x["images"] for x in v),
            "pairs_per_image_mean": float(np.mean([x["pairs_per_image"] for x in v])),
            "comp_deficit": sum(x["comp_deficit"] for x in v), "isolated": sum(x["isolated"] for x in v),
            "scene_connectivity": 1.0 - sum(x["comp_deficit"] for x in v) / need if need else 1.0,
            "precision_mean": float(np.mean([x["precision"] for x in v])), "outlier_share_mean": float(np.mean([x["outlier_share"] for x in v]))}


def to_markdown(res: dict) -> str:
    L = ["# Pair-policy evaluation", "",
         f"cache: `{res['cache_root']}`; full budget P_max = {res['p_max_full']} pairs, k_min = {res['k_min']}, two-hop reserve {res['twohop_frac']}.", "",
         "comp_deficit = sum over GT scenes of (components of the same-scene subgraph - 1); scene_conn = 1 - deficit / (sum of scene sizes - 1); "
         "isolated = images with no same-scene neighbour; precision / outliers are means over folders (share of pairs same-scene / touching an outlier image).", ""]
    for sname, sc in res["scopes"].items():
        L += [f"## Scope `{sname}`: {len(sc['folders'])} folders, {sum(sc['folders'].values())} images, budget {sc['p_max']} pairs", "",
              "| descriptor | policy | k* | pairs | pairs/img | comp_deficit | scene_conn | isolated | precision | outliers |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for kind, pol in sc["descriptors"].items():
            for name, d in pol.items():
                o = d["overall"]
                L.append(f"| {kind} | {name} | {d['k_star']} | {o['pairs']} | {o['pairs_per_image_mean']:.1f} | {o['comp_deficit']} | "
                         f"{o['scene_connectivity']:.3f} | {o['isolated']} | {o['precision_mean']:.3f} | {o['outlier_share_mean']:.3f} |")
        for kind, pol in sc["descriptors"].items():
            d = pol["budget"]
            L += ["", f"### `{sname}` per folder: {kind}, budget policy (k* = {d['k_star']}, exhaustive: {', '.join(d['exhaustive']) or 'none'})", "",
                  "| folder | images | pairs | pairs/img | comp_deficit | scene_conn | isolated | precision | outliers |", "|---|---|---|---|---|---|---|---|---|"]
            for ds, x in d["per_folder"].items():
                L.append(f"| {ds} | {x['images']} | {x['pairs']} | {x['pairs_per_image']:.1f} | {x['comp_deficit']} | {x['scene_connectivity']:.3f} | "
                         f"{x['isolated']} | {x['precision']:.3f} | {x['outlier_share']:.3f} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--labels", default="data/train_labels.csv")
    ap.add_argument("--dinov2", help="npz from scripts/dinov2_globals.py")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="build/m4/eval_pairs.md")
    a = ap.parse_args(argv)
    res = evaluate(a.cache_root, a.labels, load_config(a.config), a.dinov2)
    md = to_markdown(res)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
