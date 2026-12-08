"""After the Kaggle run `imc-m5-match`: fetch the small outputs, score the M6 train CSV, run the pair-policy evaluation
on the packed globals, write one summary. Every step is independent and skipped with a message if its input is missing.

  python scripts/m5_postrun.py all            [--kernel k230076murtazajafri/imc-m5-match] [--dir build/m5/postrun]
  python scripts/m5_postrun.py fetch|score|eval|summary   (individual steps; --dir must hold the fetched files)

Fetch pulls only m5_results.json, globals.npz and submission_train.csv (kernel output is paged: never download the cache).
Offline checks: --results/--globals/--csv override the paths (used by the tests and the local dry run).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PATTERN = r"m5_results\.json|globals\.npz|submission_train\.csv"
KERNEL = "k230076murtazajafri/imc-m5-match"


def find(d: Path, name: str) -> Path | None:
    hits = sorted(Path(d).rglob(name)) if Path(d).is_dir() else []
    return hits[0] if hits else None


def fetch(kernel: str, d: Path) -> int:
    d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts" / "kaggle_ops.py"), "output", kernel, "--path", str(d), "--file-pattern", PATTERN]
    print("$", " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT).returncode


def unpack_globals(globals_npz: Path, labels: Path, out_root: Path) -> dict[str, int]:
    """Rebuild a minimal cache-like tree (manifest.json + glob/NNNNN.npy) that scripts/eval_pairs.py can read.

    Image order is the sorted file name (the stable image index of imc.folders); an image without a stored global is 'failed'.
    """
    df = pd.read_csv(labels, usecols=["dataset", "image"])
    counts = {}
    with np.load(globals_npz) as z:
        have = set(z.files)
        for ds, g in df.groupby("dataset"):
            names = sorted(g.image.astype(str))
            if not any(f"{ds}/{n}" in have for n in names):
                continue                                      # folder not part of this run (e.g. the local dry run)
            f = out_root / ds / "packed"
            (f / "glob").mkdir(parents=True, exist_ok=True)
            status = []
            for i, n in enumerate(names):
                key = f"{ds}/{n}"
                if key in have:
                    np.save(f / "glob" / f"{i:05d}.npy", z[key].astype(np.float32))
                status.append("ok" if key in have else "failed")
            (f / "manifest.json").write_text(json.dumps({"dataset": ds, "images": names, "status": status, "sizes": {}}), encoding="utf-8")
            counts[ds] = sum(s == "ok" for s in status)
    return counts


def verdict(res: dict) -> str:
    """The M4 rule: use FlexGlue-GeM unless it is more than 2 points below DINOv2 on scene connectivity at k*."""
    sc = res["scopes"].get("dinov2_covered") or res["scopes"]["all"]
    ds = sc["descriptors"]
    if "flex_gem_clamp" not in ds or "dinov2" not in ds:
        return "cannot apply the rule: flex_gem_clamp or dinov2 missing from the evaluation"
    f = ds["flex_gem_clamp"]["budget"]["overall"]["scene_connectivity"]
    g = ds["dinov2"]["budget"]["overall"]["scene_connectivity"]
    use = "FlexGlue-GeM" if f >= g - 0.02 else "DINOv2"
    return f"scene connectivity at budget k*: flex_gem_clamp {f:.3f} vs dinov2 {g:.3f} -> rule says use {use}"


def run_eval(globals_npz: Path, d: Path, dinov2: Path | None) -> str:
    import eval_pairs
    from imc.config import load_config

    root = d / "eval_cache"
    n = unpack_globals(globals_npz, ROOT / "data" / "train_labels.csv", root)
    if not n:
        return "no folder of the labels is covered by globals.npz"
    res = eval_pairs.evaluate(root, ROOT / "data" / "train_labels.csv", load_config("configs/default.yaml"), str(dinov2) if dinov2 else None)
    (d / "eval_pairs_flexglue.md").write_text(eval_pairs.to_markdown(res), encoding="utf-8")
    (d / "eval_pairs_flexglue.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return verdict(res)


def run_score(csv: Path) -> str:
    from imc.score import score_subset

    sub = pd.read_csv(csv, dtype=str, keep_default_na=False)
    return score_subset(csv, sorted(sub.dataset.unique())).round(2).to_string(index=False)


def _f(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def summarize(results: dict | None) -> str:
    if not results:
        return "m5_results.json not found"
    L = [f"all_ok: {results.get('all_ok')}  wall: {results.get('wall_s')} s", "", "Criteria:"]
    L += [f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in (results.get("criteria") or {}).items()]
    S = results.get("steps", {})
    s4, s5, s6, s9 = (S.get(k, {}) for k in ("4_match_main", "5_early_stop_ab", "6_stats", "9_m6_guarded"))
    L += ["", f"Matching: {s4.get('pairs_total')} pairs in {s4.get('wall_s', 0):.0f} s = {s4.get('pairs_per_s')} pairs/s "
              f"(M3 estimate 7.68); stopped={s4.get('stopped')}"]
    L += ["", "Threshold grid (all folders):", "| thr | rejected | same kept | same false-reject | diff kept | outlier kept |", "|---|---|---|---|---|---|"]
    for r in s6.get("threshold_grid", []):
        L.append(f"| {r['threshold']} | {_f(r['rejected_share'])} | {_f(r['same_kept'])} | {_f(r['same_false_reject'])} | "
                 f"{_f(r['diff_kept'])} | {_f(r['outlier_kept'])} |")
    arms = {d: a for d, a in s6.get("early_stop", {}).items() if a.get("pairs")}
    if arms:
        keys = ("pairs", "es_rejects_main_accepts", "es_accepts_main_rejects", "same_pairs", "same_early_rejected", "same_rejected_by_full")
        tot = {k: sum(a.get(k, 0) for a in arms.values()) for k in keys}
        ratio = float(np.median([a["time_ratio"] for a in arms.values()]))
        L += ["", f"Early stop vs full (sampled pairs): {tot}; median per-folder time ratio es/full {ratio:.2f}"]
    if s9:
        L += ["", f"M6 look (untuned, min_covisibility {s9.get('min_covisibility')}):",
              "| folder | images | status | models | registered | pairs kept | wall s | verify s | map s |", "|---|---|---|---|---|---|---|---|---|"]
        for d, v in (s9.get("folders") or {}).items():
            st = v.get("stats", {})
            L.append(f"| {d} | {v.get('images')} | {v.get('status')} | {v.get('models')} | {v.get('registered')} | {v.get('pairs_kept')} | "
                     f"{v.get('wall_s')} | {st.get('t_verify')} | {st.get('t_map')} |")
        if s9.get("skipped_or_failed"):
            L.append(f"stage 9 did not run: {s9['skipped_or_failed']}")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["all", "fetch", "score", "eval", "summary"])
    ap.add_argument("--kernel", default=KERNEL)
    ap.add_argument("--dir", default="build/m5/postrun")
    ap.add_argument("--results")
    ap.add_argument("--globals")
    ap.add_argument("--csv")
    ap.add_argument("--dinov2", default="build/m4/dinov2_globals.npz")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    if a.step in ("all", "fetch") and fetch(a.kernel, d) != 0:
        print("fetch failed; continuing with whatever is on disk")
    results_p = Path(a.results) if a.results else find(d, "m5_results.json")
    globals_p = Path(a.globals) if a.globals else find(d, "globals.npz")
    csv_p = Path(a.csv) if a.csv else find(d, "submission_train.csv")
    parts = []
    if a.step in ("all", "summary"):
        parts.append("## Run summary\n" + summarize(json.loads(results_p.read_text(encoding="utf-8")) if results_p else None))
    if a.step in ("all", "score"):
        parts.append("## M6 train score (official metric, untuned first look)\n" + (run_score(csv_p) if csv_p else "submission_train.csv not found"))
    if a.step in ("all", "eval"):
        dino = Path(a.dinov2) if Path(a.dinov2).is_file() else None
        parts.append("## Pair policy: FlexGlue-GeM vs DINOv2\n" + (run_eval(globals_p, d, dino) if globals_p else "globals.npz not found")
                     + f"\n(full report: {d / 'eval_pairs_flexglue.md'})")
    text = "\n\n".join(parts)
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
