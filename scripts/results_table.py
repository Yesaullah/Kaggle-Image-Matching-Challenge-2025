"""Local, light: compare M11 mapping arms from their result JSON files, print a markdown table, append a run-log line.

python scripts/results_table.py build/m11/arms_a/m11_arms_a_results.json build/m11/arms_b/m11_arms_b_results.json \
    build/m11/arms_c/m11_arms_c_results.json --match-results build/m11/match/m11_match_results.json --out build/m11/table.md

A folder score counts only when the arm really ran, was not cut short by the kernel's own global time cap and was scored.
10k arms with the same kind and frac are one configuration (its seeds are averaged per dataset). Each configuration gets its
own dataset set, built from its seeds and the base seeds; deltas are against the per-dataset mean of the base seeds.

raw      datasets where every base seed and every seed of the configuration has a score.
guarded  datasets where every base seed has a score. A 10k folder counts as the base (delta 0) when it registered fewer
         images than base seed 0, came back killed / mapper_error / invalid / skipped / failed, or its mapper time
         (wall_s - t_assemble) x 1.25 exceeds the production cap max(upgrade.map_floor_s, upgrade.per_image_s * images).
         Folders cut short by the kernel's global cap are left out and listed.
rule     guarded mean delta > 2 * sd(d_i) / sqrt(n) and raw median delta >= 0, with d_i the per-dataset differences of all
         base seed pairs plus M8 minus M6 cov07 (same inputs, two runs), on the configuration's guarded datasets.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RAN = {"ok", "partial", "no_pairs", "no_models", "mapper_error", "killed", "invalid"}
FAILED = {"killed", "mapper_error", "invalid", "stage_error", "no_k10", "k10_incomplete"}      # and every "skipped*"
HIDDEN_IMAGES = 1300
CAP_SAFETY = 1.25
M8_SCORES = ROOT / "build" / "m8" / "kaggle_run" / "scores.csv"
M6_SCORES = ROOT / "build" / "m6" / "cpu_run" / "scores.csv"


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else None


def load(paths) -> tuple[list[dict], dict, dict, list[dict]]:
    """(arms, folders, scores, kernels); an arm name present in several files takes the last one."""
    arms, folders, scores, kernels = {}, {}, {}, []
    for p in paths:
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        kernels.append({"file": str(p), "variant": r.get("variant"), "wall_s": r.get("wall_s"),
                        "mapping_wall_s": r.get("mapping_wall_s"), "complete": r.get("complete"), "fatal": r.get("fatal"),
                        "identity_failed": sorted(d for d, v in r.get("identity", {}).items() if not v.get("ok"))})
        for a in r.get("arms", []):
            arms[a["name"]] = a
            folders[a["name"]] = r.get("folders", {}).get(a["name"], {})
            scores[a["name"]] = r.get("scores", {}).get(a["name"], {})
    return list(arms.values()), folders, scores, kernels


def read_scores(path, arm: str | None = None) -> dict | None:
    """{dataset: score} from an M6 / M8 scores.csv (`arm` filters the M6 file's arm column); None if the file is absent."""
    if not path or not Path(path).is_file():
        return None
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["dataset"]: float(r["score"]) for r in csv.DictReader(f) if arm is None or r.get("arm") == arm}


def production_cap(config) -> dict:
    from imc.config import load_config

    up = load_config(config)["upgrade"]
    return {"per_image_s": float(up["per_image_s"]), "map_floor_s": float(up["map_floor_s"])}


def valid_score(folder: dict | None, score: dict | None) -> float | None:
    if not folder or not score or "score" not in score:
        return None
    if folder.get("status") not in RAN or folder.get("clipped_by_global_cap"):
        return None
    return float(score["score"])


def mapper_s(folder: dict) -> float | None:
    """Time the production cap applies to: the folder's wall time without store assembly."""
    w = folder.get("wall_s")
    return None if w is None else max(0.0, w - (folder.get("t_assemble") or 0.0))


def guard(folder: dict | None, value: float | None, base_registered: int, cap: dict) -> tuple[str, str]:
    """("arm" | "base" | "out", reason) for one 10k folder of one seed."""
    status = (folder or {}).get("status")
    if status is None:
        return "out", "no result"
    if status.startswith("skipped"):
        return "base", status
    if folder.get("clipped_by_global_cap"):
        return "out", "clipped by the kernel's global cap"
    if status in FAILED:
        return "base", status
    if value is None:
        return "out", "not scored"
    got = folder.get("registered") or 0
    if got < base_registered:
        return "base", f"registered {got} < {base_registered}"
    t, limit = mapper_s(folder), max(cap["map_floor_s"], cap["per_image_s"] * (folder.get("images") or 0))
    if t is not None and t * CAP_SAFETY > limit:
        return "base", f"{t:.0f} s x {CAP_SAFETY} > cap {limit:.0f} s"
    return "arm", ""


def timing(names: list[str], folders: dict) -> dict:
    """Mapper seconds over the folders that ran (not clipped) in the named arms."""
    rows = [(d, mapper_s(f), f.get("images") or 0, f.get("registered") or 0) for n in names for d, f in folders[n].items()
            if f.get("status") in RAN and not f.get("clipped_by_global_cap") and mapper_s(f) is not None]
    per = [(t / i, d) for d, t, i, _ in rows if i]
    total, images = sum(r[1] for r in rows), sum(r[2] for r in rows)
    worst = max(per) if per else (None, None)
    return {"mapping_s": round(total, 1), "registered": sum(r[3] for r in rows),
            "s_per_image_mean": None if not per else round(mean(x for x, _ in per), 2),
            "s_per_image_max": None if not per else round(worst[0], 2), "s_per_image_max_dataset": worst[1],
            "projected_hidden_mapping_s": round(total / images * HIDDEN_IMAGES) if images else None}


def harness_check(base0: str | None, per: dict, m8: dict | None, m6: dict | None) -> dict | None:
    """Base seed 0 against M6 cov07 on the datasets where M8 and M6 cov07 gave exactly the same score."""
    if m8 is None or m6 is None or base0 is None:
        return None
    agreed = sorted(d for d in set(m8) & set(m6) if m8[d] == m6[d])
    have = [d for d in agreed if d in per[base0]]
    diff = {d: abs(round(per[base0][d], 2) - m6[d]) for d in have}
    return {"agreed": agreed, "checked": have, "not_run": sorted(set(agreed) - set(have)),
            "mismatch": {d: [round(per[base0][d], 2), m6[d]] for d in have if diff[d] > 1e-6},
            "max_abs_diff": round(max(diff.values()), 2) if diff else None}


def compare(arms: list[dict], folders: dict, scores: dict, cap: dict, m8: dict | None = None, m6: dict | None = None) -> dict:
    names = [a["name"] for a in arms]
    bases = [a["name"] for a in sorted((a for a in arms if a["kind"] == "base"), key=lambda a: a["seed"])]
    base0 = next((a["name"] for a in arms if a["kind"] == "base" and a["seed"] == 0), None)
    per = {n: {} for n in names}
    for n in names:
        for d in folders[n]:
            v = valid_score(folders[n][d], scores[n].get(d))
            if v is not None:
                per[n][d] = v
    datasets = sorted({d for n in names for d in folders[n]})
    base_ok = [d for d in datasets if base0 and all(d in per[n] for n in bases)]
    base_mean = {d: mean(per[n][d] for n in bases) for d in base_ok}
    arm_info = {}
    for a in arms:
        n = a["name"]
        arm_info[n] = {"kind": a["kind"], "seed": a["seed"], "frac": a.get("frac", 1.0), "datasets_scored": len(per[n]),
                       "mean_on_base_datasets": mean(per[n][d] for d in base_ok if d in per[n]), **timing([n], folders),
                       "timeouts": sorted(d for d, f in folders[n].items() if f.get("status") in ("partial", "killed")),
                       "low_up_coverage": sorted(d for d, f in folders[n].items()
                                                 if f.get("up_selected") and f.get("up_used", 0) < 0.999 * f["up_selected"])}
    groups: dict = {}
    for a in arms:
        if a["kind"] != "base":
            groups.setdefault((a["kind"], a.get("frac", 1.0)), []).append(a["name"])
    configs = {}
    for (kind, frac), seeds in groups.items():
        raw, guarded, kept, out = {}, {}, [], []
        for d in base_ok:
            values = []
            for n in seeds:
                f = folders[n].get(d)
                take, why = guard(f, per[n].get(d), folders[base0][d].get("registered") or 0, cap)
                if take == "out":
                    out.append(f"{n}/{d} ({why})")
                    continue
                values.append(per[n][d] if take == "arm" else base_mean[d])
                if take == "base":
                    kept.append(f"{n}/{d} ({why})")
            if values:
                guarded[d] = mean(values) - base_mean[d]
            if all(d in per[n] for n in seeds):
                raw[d] = mean(per[n][d] for n in seeds) - base_mean[d]
        # noise of the base pipeline on the same datasets
        diffs = [per[a][d] - per[b][d] for a, b in itertools.combinations(bases, 2) for d in guarded]
        n_seed_diffs = len(diffs)
        if m8 is not None and m6 is not None:
            diffs += [m8[d] - m6[d] for d in guarded if d in m8 and d in m6]
        sd = statistics.stdev(diffs) if len(diffs) >= 2 else None
        n = len(guarded)
        threshold = None if sd is None or not n or len(bases) < 2 else 2.0 * sd / math.sqrt(n)
        g_delta, median = mean(guarded.values()), statistics.median(raw.values()) if raw else None
        rule = None if threshold is None else bool(g_delta > threshold and median is not None and median >= 0)
        configs["+".join(seeds)] = {
            "kind": kind, "frac": frac, "arms": seeds, "n_common": n, "n_raw": len(raw),
            "base_mean": mean(base_mean[d] for d in guarded), "guarded_delta": g_delta,
            "guarded_mean": None if not n else mean(base_mean[d] + x for d, x in guarded.items()),
            "mean_delta": mean(raw.values()), "median_delta": median, "deltas": raw, "guarded_deltas": guarded,
            "noise_sd": sd, "noise_n": len(diffs), "noise_n_seed_pairs": n_seed_diffs, "threshold": threshold,
            "score_rule": rule, "guarded_kept_base": kept, "left_out": out, **timing(seeds, folders)}
    return {"base0": base0, "bases": bases, "names": names, "datasets": datasets, "per": per, "base_mean": base_mean,
            "arms": arm_info, "configs": configs, "cap": cap, "harness": harness_check(base0, per, m8, m6),
            "free_pair": m8 is not None and m6 is not None}


def markdown(c: dict, folders: dict, kernels: list[dict]) -> str:
    names, cfgs = c["names"], c["configs"]
    f2 = lambda x, sign="": "-" if x is None else format(x, sign + ".2f")      # noqa: E731
    cols = ["dataset", *names, "base mean"] + [f"{kind} {label}" for label in cfgs for kind in ("raw d", "guarded d")]
    lines = ["# M11 arms", "",
             f"Official metric, percent. Base seeds: {', '.join(c['bases']) or 'none'}. `*` = mapper hit its folder cap. "
             "`-` = not run, clipped or not scored.", "",
             "| " + " | ".join(cols) + " |", "|---|" + "---|" * (len(cols) - 1)]
    for d in c["datasets"]:
        cells = []
        for n in names:
            v = c["per"][n].get(d)
            star = "*" if folders[n].get(d, {}).get("status") in ("partial", "killed") else ""
            cells.append(f2(v) + (star if v is not None else ""))
        cells.append(f2(c["base_mean"].get(d)))
        for s in cfgs.values():
            cells += [f2(s["deltas"].get(d), "+"), f2(s["guarded_deltas"].get(d), "+")]
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    lines += ["", "## Decision", "",
              "| 10k configuration | datasets (guarded / raw) | base mean | guarded mean | guarded delta | threshold 2 sd/sqrt(n) "
              "| sd (values) | raw mean delta | raw median delta | score rule |", "|---|" + "---|" * 9]
    for label, s in cfgs.items():
        rule = s["score_rule"]
        lines.append(f"| {label} | {s['n_common']} / {s['n_raw']} | {f2(s['base_mean'])} | {f2(s['guarded_mean'])} | "
                     f"{f2(s['guarded_delta'], '+')} | {f2(s['threshold'])} | {f2(s['noise_sd'])} ({s['noise_n']}) | "
                     f"{f2(s['mean_delta'], '+')} | {f2(s['median_delta'], '+')} | {'-' if rule is None else 'pass' if rule else 'fail'} |")
    lines += ["", "## Mapper time (wall time without assembly)", "",
              "| arm or configuration | datasets scored | registered | mapper s | s/image mean | s/image max (dataset) | mapper s for 1300 images |",
              "|---|---|---|---|---|---|---|"]
    rows = [(n, c["arms"][n], c["arms"][n]["datasets_scored"]) for n in names]
    rows += [(f"10k {label}", s, "-") for label, s in cfgs.items()]
    for label, s, scored in rows:
        worst = "-" if s["s_per_image_max"] is None else f"{s['s_per_image_max']:.2f} ({s['s_per_image_max_dataset']})"
        lines.append(f"| {label} | {scored} | {s['registered']} | {s['mapping_s']:.0f} | {f2(s['s_per_image_mean'])} | {worst} | "
                     f"{s['projected_hidden_mapping_s'] or '-'} |")
    notes = [f"Production cap used by the guard: max({c['cap']['map_floor_s']:g}, {c['cap']['per_image_s']:g} * images) s, "
             f"safety factor {CAP_SAFETY}."]
    for label, s in cfgs.items():
        if s["guarded_kept_base"]:
            notes.append(f"{label}, counted as base: {'; '.join(s['guarded_kept_base'])}.")
        if s["left_out"]:
            notes.append(f"{label}, left out: {'; '.join(s['left_out'])}.")
    h = c["harness"]
    if h is None:
        notes.append("Harness check not available (needs base seed 0 and both scores.csv files).")
    else:
        text = (f"Harness check: base seed 0 equals M6 cov07 on {len(h['checked']) - len(h['mismatch'])} of {len(h['checked'])} "
                f"checked folders ({len(h['agreed'])} where M8 and M6 agree exactly), largest difference {f2(h['max_abs_diff'])}.")
        if h["mismatch"]:
            text += " Differ (base seed 0 / M6): " + "; ".join(f"{d} {a:.2f} / {b:.2f}" for d, (a, b) in h["mismatch"].items()) + "."
        if h["not_run"]:
            text += f" Not run: {', '.join(h['not_run'])}."
        notes.append(text)
    if not c["free_pair"]:
        notes.append("M8/M6 free pair missing: the noise estimate uses base seed pairs only.")
    if len(c["bases"]) < 2 or c["base0"] is None:
        notes.append("Fewer than two base seeds or no base seed 0: no score rule.")
    for n in names:
        if c["arms"][n]["low_up_coverage"]:
            notes.append(f"{n}: some selected pairs had no 10k matches (4k used): {', '.join(c['arms'][n]['low_up_coverage'])}.")
    for k in kernels:
        if k["fatal"]:
            notes.append(f"{k['file']}: FATAL {k['fatal']}.")
        if k["identity_failed"]:
            notes.append(f"{k['file']}: 4k/10k identity check failed for {', '.join(k['identity_failed'])}.")
        if not k["complete"]:
            notes.append(f"{k['file']}: run incomplete.")
    lines += ["", "## Notes", "", *[f"- {x}" for x in notes], "",
              "Score rule: guarded mean delta above the threshold and raw median delta not negative. The time guard is checked "
              "separately (docs/M10.md)."]
    return "\n".join(lines) + "\n"


def run_log_line(c: dict, kernels: list[dict], match: dict | None) -> dict:
    arm_keys = ("kind", "seed", "frac", "datasets_scored", "mean_on_base_datasets", "mapping_s", "s_per_image_mean", "s_per_image_max")
    cfg_keys = ("kind", "frac", "n_common", "n_raw", "base_mean", "guarded_mean", "guarded_delta", "threshold", "noise_sd", "mean_delta",
                "median_delta", "score_rule", "s_per_image_mean", "s_per_image_max", "guarded_kept_base", "left_out")
    line = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "module": "M11", "cap": c["cap"], "harness": c["harness"],
            "arms": {n: {k: s.get(k) for k in arm_keys} for n, s in c["arms"].items()},
            "comparisons": {n: {k: s.get(k) for k in cfg_keys} for n, s in c["configs"].items()},
            "scores": c["per"], "kernels": kernels, "gpu_hours": 0.0}
    if match:
        total = match.get("match_total", {})
        line["match"] = {"wall_s": match.get("wall_s"), "pairs_per_s": total.get("pairs_per_s"), "ok": total.get("ok"),
                         "missing": total.get("missing")}
        line["gpu_hours"] = round((match.get("wall_s") or 0) / 3600, 3)
    return line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Markdown comparison of M11 arm results; appends to the run log.")
    ap.add_argument("results", nargs="+", help="*_results.json of the arms kernels")
    ap.add_argument("--match-results", help="m11_match_results.json (GPU hours for the run log)")
    ap.add_argument("--m8-scores", default=str(M8_SCORES), help="M8 scores.csv ('' to leave out)")
    ap.add_argument("--m6-scores", default=str(M6_SCORES), help="M6 CPU run scores.csv, cov07 arm ('' to leave out)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"), help="production upgrade cap")
    ap.add_argument("--out", help="also write the markdown here")
    ap.add_argument("--log", default=str(ROOT / "build" / "runs.jsonl"))
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    arms, folders, scores, kernels = load(a.results)
    c = compare(arms, folders, scores, production_cap(a.config), read_scores(a.m8_scores), read_scores(a.m6_scores, "cov07"))
    text = markdown(c, folders, kernels)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    if not a.no_log:
        match = json.loads(Path(a.match_results).read_text(encoding="utf-8")) if a.match_results else None
        Path(a.log).parent.mkdir(parents=True, exist_ok=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(run_log_line(c, kernels, match)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
