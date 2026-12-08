# MODULES: one module per Claude Code session

**Rule (from the user, 2026-11-26):** development is modular. One module is built per session. **If a module needs plan mode, say so before starting it** (flagged "PLAN MODE" below).
**Source of truth for the design:** `PLAN.md` (revision 4, with the score-first protocol in section 7A). Section numbers below refer to it.
**Evidence labels:** estimates marked [E] are mine and unmeasured.

## How a session works
1. Start: read this file and the module's entry; confirm the module's inputs exist.
2. Build only that module, with its tests. Do not start the next module.
3. End: run the module's acceptance check, write a short note in `docs/<module>.md` (what was built, interfaces, known gaps), and update the status column here.
4. Anything that runs on Kaggle (a notebook push, a dataset upload, a submission) needs the user's approval first. A submission uses one of the 5 per day.

## Proposed layout (created by M0)
`imc/` Python package (pipeline code) · `configs/` YAML configs · `notebooks/` Kaggle notebook sources · `scripts/` local tools · `tests/` pytest tests · `docs/` per-module notes · `data/` local data (private to the team) · `tools/imc25_utils/` official scorer (already downloaded). Plan files stay at the top level.

## Order and status

Order is score-first (PLAN.md section 7A): frozen FlexGlue reaches the board before anything else. "Plan mode" = the module has real design choices that later modules depend on, so it gets a plan reviewed with the user before code is written.

| # | Module | Needs | Plan mode? | Effort [E] | Status |
|---|---|---|---|---|---|
| M0 | Scaffold and local tooling | – | No | 1–2 h | done (2026-11-26, docs/M0.md) |
| M1 | Data inventory and local scorer harness | M0 | No | 0.5 day | done (2026-11-26, docs/M1.md) |
| M2 | Kaggle operations tooling | M0 | No | 0.5 day | done (2026-11-26, docs/M2.md; env check not yet run on Kaggle) |
| M3 | FlexGlue packaging and T4 smoke test | M2, user approval to run on Kaggle | No (but it produces the numbers M4 depends on) | 1–2 days incl. Kaggle waits | done (2026-11-28, docs/M3.md; T4 x2 offline run OK; match 260 ms/pair at 4k, 296 ms at 10k; 2 flagged items) |
| **M4** | **Pipeline core: data contracts, keypoint and descriptor cache, pair generation** | M1, M3 | **YES, first one** | 1.5–2 days | done (2026-11-29, docs/M4.md; Kaggle v2 all criteria pass; FlexGlue-GeM pair policy chosen over DINOv2 by the M4 rule, scene connectivity 1.000 vs 1.000) |
| M5 | Matching engine: FlexGlue over pairs on two GPUs, covisibility filter, match storage | M4 | No (follows M4's plan) | 1 day | done (2026-11-29, docs/M5.md; Kaggle run imc-m5-match v1 all criteria pass: 54,265 pairs at 7.43 pairs/s, 2h08m; bundle with stage-9 import fix regenerated, NOT pushed) |
| M6 | COLMAP bridge: matches to database, verification, multi-model mapping, `submission.csv` | M5, M1 | **YES** | 2–3 days | done (2026-11-29, docs/M6.md; Kaggle CPU run imc-m6-cpu on real M5 matches: mean train score 73.4 with min_covisibility 0.7, 68.1 with 0.5; defaults set in configs/default.yaml) |
| M7 | Time guard, atomic CSV, subprocess safety | M6 | **YES** | 1 day | built locally 2026-11-29, 196 tests pass, Opus-reviewed; Linux/Kaggle behaviour unverified until M8 (docs/M7.md) |
| M8 | Notebook assembly and first scored submission (frozen FlexGlue, rank C) | M5–M7 | No | 1 day + Kaggle runs | DONE: full run 12342 s, 13/13 ok, offline 73.74; submitted, public score 68.04 (2026-11-30); diag kernel imc-m8-diag pushed (docs/M8.md) |
| M9 | Reproduce the 1st-place baseline (parallel, time-boxed to one day) | M2 | No | 1 day | built 2026-11-29 (docs/M9.md; winner's own notebook copied with path changes only, pinned py3.11 image; 8 tests pass, Opus-reviewed); save run passed 2026-11-30 (5 imgs, py3.11); NOT submitted, held for rule 6c (user decision) |
| M10 | Loss audit and experiment harness | M1, M8 | No | 1–1.5 days | DONE 2026-12-01: audit and arm runs complete (docs/M10.md, build/m10/audit_run, build/m11/table.md) |
| M11 | Keypoint-budget upgrade with a heuristic ranker (rank B) | M8, M10 | No | 1 day | DONE 2026-12-01: 10k upgrade rejected (mean 73.20 vs 4k 73.54 on train, 2 seeds vs 3); stays off, no submission (docs/M11.md) |
| M12 | Allocator: labels, features, cross-validation (rank A) | M10, M11 | **YES** | 3–4 days | not started |
| M13 | Tuning levers and ablations | M8, M10 | No | 1–2 days + runs | not started |
| M14 | Optional: MASt3R rescue pass (rung 3) | M10 shows headroom | **YES** | 2–3 days | not started |
| M15 | Report extras: SIFT/ORB reference, ARI and outlier metrics, bonus study, LaTeX report | varies | No | 2–4 days | not started |

## Which module needs plan mode first: **M4**
M0 to M3 have clear specifications: a folder layout, a scorer wrapper, Kaggle command scripts, and a smoke test with pass/fail answers. M3 is where the real numbers come from (does FlexGlue load offline, how fast is a T4 pair at 4k and 10k keypoints, how much memory). M4 is the first place where several valid designs exist and every later module is built on the choice:
- the storage format and naming of keypoints, descriptors, matches and per-folder results (the data contracts);
- how a folder's work is split across the two T4s;
- the pair-generation policy (exhaustive vs DINOv2 top-k vs two-hop) and its budget, which depends on M3's timings and on hidden folder sizes that are only known at run time (about 1,300 images in total).

So the order is: build M0–M3, then run **M4 in plan mode** with M3's measurements in hand.

Later plan-mode modules, so you can expect them: **M6** (how to bridge matches into COLMAP and read multiple models; this has many failure modes), **M7** (how the time guard, interruptible subprocesses and the atomic CSV fit together), **M12** (label definition, group-wise splits and leakage control for the allocator), **M14** (only if the audit shows headroom).

## Module details

### M0 Scaffold and local tooling
- **Builds:** the layout above; `requirements-local.txt` (numpy, scipy, pandas, scikit-learn, pytest, h5py, opencv-python); a `README.md`; a `docs/` folder; a config loader; a tiny logging helper; `.gitignore`-style notes (the folder is not a git repository).
- **Done when:** `pytest` runs with one trivial test and the package imports.
- **Out of scope:** any pipeline logic.

### M1 Data inventory and local scorer harness
- **Builds:** find and fetch the training labels and thresholds (`train_labels.csv`, `train_thresholds.csv` per the winner's README; they were not in the first page of the competition's file list); a dataset inventory (folders, image counts, scenes, outliers, finite-pose coverage, landmark/source-group map); a wrapper around `tools/imc25_utils/metric.py` that scores a submission CSV against the training labels and prints per-dataset score, mAA and clustering; a submission-schema validator (header with `image_id`, `;`-separated values, `nan` rules, every sample ID present once); the toy check of the association rule (PLAN.md section 3, E0).
- **Done when:** a perfect hand-made submission scores 100 on a training folder, a shuffled one scores near 0, and the validator rejects broken files.
- **Needs from the user:** nothing, if the labels download through the Kaggle command-line tool. If not, tell me where to find them.

### M2 Kaggle operations tooling
- **Builds:** scripts wrapping the `kaggle` command line: create and push a notebook from `notebooks/`, poll its status, fetch output, upload a private dataset, check quota and submission limits; a **notebook metadata template** (GPU T4 ×2, internet on or off); the **environment-check notebook** that prints GPU, Python, torch, CUDA, pycolmap availability, disk and RAM, and whether pip can install.
- **Done when:** the scripts run in a dry-run mode locally. Running the environment-check notebook on Kaggle needs your approval.
- **Safety:** no submission command is ever run without asking.

### M3 FlexGlue packaging and T4 smoke test
- **Builds:** a private Kaggle dataset with `flexglue.pth`, the DINOv3 licence text, and wheels for FlexGlue, LightGlue and the detector (DaD or ALIKED); a smoke notebook that, offline, loads the weights, matches one pair at 4k and 10k keypoints in fp16, handles zero or one keypoint, and prints time and peak memory.
- **Done when:** the notebook completes with internet off on a T4, with measured per-pair times saved to `docs/M3.md`. These numbers decide the pair budget in M4 and the hidden-run arithmetic (PLAN.md section 8).
- **Gates it settles:** R1 (DINOv3 terms, with your reading), R2 offline loading, R3 T4 execution. If it fails, the fallback order in PLAN.md section 7A applies.
- **Needs from the user:** download the 541 MB weights file (or approve my downloading it), approve the dataset upload and the notebook runs.

### M4 Pipeline core (PLAN MODE)
- **Plans and builds:** data contracts; per-folder orchestration; keypoint extraction (up to 10,000, response-sorted, corner coordinates) with a cache; FlexGlue descriptor cache; pair generation (exhaustive for small folders, DINOv2 top-k plus two-hop for large); a pair budget chosen from M3's timings; the two-GPU split.
- **Done when:** on a training folder the module emits keypoints, descriptors and a pair list that a later module can read, with tests for formats and determinism.
- **Carried over from M3 (must be resolved here):** the ALIKED coordinate convention. M3 measured a residual of about -1 px in x with `origin="corner"` (the `center` control also missed 0), while DaD was clean at 0 px (docs/M3.md, Source findings). M4 must test this on real images with a known-good check, fix the detector adapter, and add a test that pins the convention. Not done until this has a written answer in docs/M4.md.

### M5 Matching engine
- **Builds:** FlexGlue sparse matching over the pair list at 4k keypoints in fp16 on two GPUs, with the covisibility filter and recorded scores, and the match store M6 reads. Early stop evaluated as an option.
- **Done when:** a training folder's matches are produced and their raw statistics look sane (inlier ratios, rejected-pair share).

### M6 COLMAP bridge (PLAN MODE)
- **Plans and builds:** matches into a COLMAP database (using the official helpers), geometric verification, the incremental multi-model mapper, model-to-cluster assignment, `outliers` rows, and the `submission.csv` writer in the exact sample format.
- **Done when:** a training folder goes end to end and M1's harness scores the result; the output passes the schema validator.

### M7 Time guard and safe output (PLAN MODE)
- **Plans and builds:** the rules of PLAN.md section 8: cheap-pass-first phase order, interruptible mapping subprocesses, a schema-checked full CSV written early, atomic per-folder replacement, deadline checks that cannot be bypassed by a long call.
- **Done when:** tests with artificially slow folders show the notebook still ends with a valid full CSV before a configured deadline.

### M8 Notebook assembly and first scored submission
- **Builds:** the Kaggle notebook that runs M4 to M7 on the competition's test data, offline.
- **Done when:** a full run on Kaggle completes within the time limit and produces a valid `submission.csv`. **A submission then needs your approval.** The result is the first board score for rank C.

### M9 Baseline reproduction (parallel track)
- **Builds:** a copy of the 1st-place notebook, with only the path changes needed. Time-boxed to one day of effort; otherwise use the 4th-place notebook or an audited public copy (PLAN.md section 7A).
- **Done when:** one scored run, or a documented decision to use the fallback.

### M10 Loss audit and experiment harness
- **Builds:** per-dataset diagnostics (PLAN.md section 10, E2, including the three counterfactuals), a paired-run runner with mapper seeds, result tables, and a run log (config, scores, times, GPU hours).

### M11 Upgrade path with a heuristic ranker
- **Builds:** the 10k-keypoint upgrade pass for pairs ranked by a hand-set rule, within a time budget (PLAN.md rank B).

### M12 Allocator (PLAN MODE)
- **Plans and builds:** the label definition, features, source-group split and leakage controls, the logistic fit and cross-validation, and comparison against the heuristic and the covisibility-score control (PLAN.md section 6).

### M13 Tuning levers and ablations
- **Builds:** configuration sweeps for keypoint budget, filter threshold, detector, pair source, rotation retry and early stop, on dev groups only.

### M14 MASt3R rescue pass (optional, PLAN MODE)
- **Starts only if** the M10 audit shows recoverable unregistered images that FlexGlue also misses.

### M15 Report extras
- **Builds:** the SIFT/ORB reference row, ARI and outlier precision/recall/F1, the NVS-NAR-IQA bonus study (access is granted; `scores.json` and the 12.55 GB archive are not downloaded yet; check the dataset's terms before uploading to Kaggle), figures, tables, and the CVPR-template LaTeX report.

## Dependencies at a glance
M0 → M1, M2 → M3 → **M4 (plan mode)** → M5 → M6 (plan mode) → M7 (plan mode) → M8 → M10 → M11 → M12 (plan mode) → M13. M9 runs in parallel after M2. M14 and M15 are last.
