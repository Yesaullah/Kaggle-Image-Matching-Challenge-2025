# PLAN (revision 4): FlexGlue + COLMAP with a trained keypoint-budget allocator, on top of a reproduced IMC 2025 winner

**Status:** revision 4, 2026-11-26. Nothing has been run: no code, no experiments, no submissions. Earlier plans are kept as `PLAN_rev2_backup.md` and `PLAN_rev3_backup.md`; an outside review is in `PLAN_review_GPT-6.md`.
**Team:** two students, Yesaullah and Murtaza. **Build order and sessions:** see `MODULES.md` (one module per session).
**Evidence labels:** **[V]** checked against the named source on 2026-11-26. **[R2]** carried over from revision 2's research (2026-11-11/12), not re-checked. **[G6]** a claim made by the outside review that I did not verify myself. **[E]** my own estimate or inference. **Unverified** = could not confirm. Every time and GPU figure in this plan is an [E] until measured.

---

## 0. Headline numbers (read this first)

### 0.1 Expected complete training time

The only component the team trains is a small **keypoint-budget allocator** (section 6). It is a regularised logistic regression on CPU. Nearly all of its "training time" is generating labelled data by running the matcher on training images.

| What | Estimate [E] | Basis |
|---|---|---|
| **Allocator fitting** (all cross-validation folds plus the final refit) | **under 1 hour on CPU, 0 GPU** | tabular logistic regression on a few thousand to tens of thousands of rows |
| **Allocator training data** (match about 8,000 sampled training pairs at 4k and 10k keypoints, then verify) | **about 8 physical GPU-hours** (about 4 wall-hours on two T4s) | 8,000 pairs × about 3.1 T4-seconds (0.9 s at 4k + 2.2 s at 10k; these per-pair times are guesses, FlexGlue's paper timed an RTX 4090, not a T4) |
| **Complete training pipeline** (label generation + fitting + one locked re-check) | **about 10–12 physical GPU-hours, about 1 CPU-hour** | adds validation overhead and one rerun |
| **Entire project compute**, including reproduction, caches, development, ablations and final hidden-set runs | **about 75–86 physical GPU-hours** | ledger in section 9; hard cap 100 |
| Same in Kaggle quota terms | **roughly 1–1.5 weeks** of the two accounts' combined quota (30 session-hours per account per week) | depends on whether a dual-T4 session is charged as 1× or 2× (Unverified) |
| **Hidden-set run of the final notebook** | **about 3.75–7.0 h**, hard limit 9 h | arithmetic in section 8; break-even scenarios, not benchmarks |

No neural network is trained or fine-tuned. FlexGlue, DaD (or ALIKED) and DINOv2 are used frozen.

### 0.2 Headline plan

| Item | Proposal |
|---|---|
| Where we compete | Kaggle "Image Matching Challenge 2025 Ongoing" (notebook-only, T4 ×2, offline, assumed ≤ 9 h) |
| Required baseline | Reproduce the 1st-place solution (ns64: MASt3R + COLMAP, 56.00 private / 52.64 public in 2025) |
| Primary method | **FlexGlue** (sparse-to-dense matcher with built-in pair rejection) → covisibility filter → multi-model COLMAP, with a **trained allocator** choosing which image pairs get a 10,000-keypoint budget instead of 4,096 |
| Why | FlexGlue's authors report **61.23 / 65.65 / 74.07** on this exact leaderboard for no filter / filter / filter at 10k keypoints, against 55.67 for LoMa-B and 65.56 for the then-top entry [V]. The 10k configuration is the large gain but is the expensive one, which is exactly what an allocator addresses. |
| Fallbacks, in order | Score-first (section 7A): the selected notebook is always the highest-scoring one already run on the board; frozen FlexGlue at 4k goes up before the winner reproduction; the 10k upgrades use a hand-set ranker first and the trained allocator only if it beats it |
| Success measure | See section 11 (decision rules). Published reference points are 65.65 (4k) and 74.07 (10k), authors' own pipeline. We have no evidence yet that a two-student reproduction reaches them. |
| Gate before any GPU work | Both accept the competition rules; form the Kaggle team (section 14, step 0) |

---

## 1. Context

**Course task** (`Instructions.txt`, the controlling spec): reproduce a top-10 solution from Kaggle's Image Matching Challenge 2025 [R2], propose "your own model" that improves it, grading is relative (best-performing novel model gets the most marks), deliver a CVPR-template LaTeX report; optional bonus on the NVS-NAR-IQA dataset. The second brief (`CampusVision_Computer_Vision_Project_Brief.pdf`, AI-4002) is followed only where compatible (section 13).

**Standing constraints (from the user, apply to every session):** the submission and any training happen on Kaggle under the competition rules; the project is scored on the Kaggle leaderboard score, so every choice should aim at the highest achievable score.

**Competition rules** (original 2025 rules [R2]; assumed to carry over to the ongoing version, Unverified because its rules list has no Code Requirements page): notebook-only code competition, run ≤ 9 h, internet off, publicly available external data and pretrained models allowed, output `submission.csv`, 5 submissions per day per team, hidden test about 1,300 images [R2]. **Plan for about 1,300 hidden test images** [V: Data page; `docs/M1.md`]. The ongoing `sample_submission.csv` (1,945 rows, 13 folders) is the **training set**: its (dataset, image) pairs equal the label rows exactly, so it is not the hidden test's size (an earlier note here that budgeted for 1,945 was wrong). **Hidden folder names and sizes are unknown**, so the switch between exhaustive and top-k pairing and the pair budget must be decided at run time from each folder's actual size. Training folders reach 225 images (about 25,000 exhaustive pairs). Hardware used by 2025 top teams: T4 ×2 (16 GB each, **no native bf16**) [R2].

**Quota [V, Kaggle API]:** this account has 108,000 s (30 h) of GPU quota per week, none used, resetting Sat 2026-11-28 00:00 UTC. Murtaza's account is assumed identical (Unverified). Neither account has accepted the competition rules, and no Kaggle team exists.

---

## 2. Leaderboard snapshot (2026-11-26) [V]

| Rank | Team | Score | Date |
|---|---|---|---|
| 1 | Philipp Lindenberger (first author of FlexGlue) | 77.90 | 2026-11-12 |
| 2 | ワンジェ | 71.68 | 2026-11-24 |
| 3 | isi | 65.56 | 2026-09-15 |
| 4 | xtcpete | 61.55 | 2026-11-18 |
| 5 | Abdul Rahman Azam 1 (probably a classmate; Unverified) | 57.98 | 2026-11-16 |
| 6–8 | stpete_ishii 56.53, fcv 54.88, CAR 54.05 | | |

- The paper's "top leaderboard" row (65.56) is the `isi` entry, so FlexGlue's Table 5 predates the later scores [V].
- Several recent entries (57.98, 61.55, 71.68) were submitted after FlexGlue's 26 Oct code release. That they use it is **my speculation**. If it is true, a plain frozen FlexGlue run will not stand out in a class where others can also use it, and the margin has to come from the 10k budget and the trained allocator.
- I found no public description of the methods at 61.55 and above. The workshop page lists a challenge slot with no method [V].

---

## 3. The metric (official `metric.py`; I read the code in revision 2, the outside review reports running it) [R2][G6]

- Each test "dataset" is a folder mixing one or more look-alike scenes plus outliers. Per image we output a scene cluster label (or `outliers`) and a camera pose.
- Per dataset: **mAA** (recall-like: images posed within per-scene distance thresholds after similarity alignment, thresholds 1 cm to 1 m) and a **clustering score** (precision-like). Dataset score = harmonic mean. Final = mean over datasets × 100. Datasets weigh equally whatever their size.
- Cluster size counts every labelled image, even with a `nan` pose. Merging look-alike scenes hurts clustering; failing to register or splitting a scene hurts mAA.
- **Association rule:** the page says the cluster maximising mAA is chosen; the code's `np.lexsort((-mAA, -overlap))` has overlap as the primary key. The outside review reports a CPU check showing the overlap-primary behaviour [G6]. Re-run it locally in step 1 (hand-made CSVs, CPU, not a submission). Server-side arguments remain Unverified.
- Use the fixed `metric.py` (the 23 May 2025 fix) from `eduardtrulls/imc25-utils`. [R2]
- The baseline's per-dataset split between mAA and clustering is unknown. The one published split: the winner's local result on `ETs` is mAA 42.31, clustering 100.00 (score 59.46) [V: winner's README, via subagent]. FlexGlue's disambiguation filter targets the clustering term; its keypoint budget targets mAA.

---

## 4. Evidence base for the primary method

### 4.1 FlexGlue, verified facts [V: arXiv 2610.32976v1 and the cvg/FlexGlue repository]

- **What it is:** a network that takes two images plus point coordinates in the first, estimates the corresponding coordinates in the second, and **rejects the pair if the images do not show the same place**. Built on DINOv3 ConvNeXt-B descriptors. Authors: Lindenberger, Sarlin, Miksik, Pollefeys.
- **Table 5 ("SfM with distractors", IMC 2025)**, columns Private / Public / Ongoing:

  | Matching | Filter | Private | Public | Ongoing |
  |---|---|---|---|---|
  | Top leaderboard entry | n/a | 56.00 | 52.64 | 65.56 |
  | LoMa-B | none | 57.01 | 53.34 | 55.67 |
  | FlexGlue | none | 61.74 | 60.86 | **61.23** |
  | FlexGlue | FlexGlue | 66.04 | 65.18 | **65.65** |
  | LoMa-B at 10k keypoints | none | timeout | timeout | timeout |
  | FlexGlue at 10k keypoints | FlexGlue | 74.62 | 73.78 | **74.07** |

- Table 9 (4,096 keypoints, 1024 px detection, 512 px model input, sparse mode) lists the ongoing score by detector: SuperPoint 66.6, DaD 65.7, RaCo 66.6. ALIKED is not in that table. Whether Table 5 used DaD is **not stated**; the 65.7 vs 65.65 match is suggestive only.
- **Not stated in the paper:** how image pairs were chosen for the IMC runs, the SfM tool for IMC (COLMAP via hloc is stated for ETH3D), the Kaggle GPU and run time of any entry, and any Kaggle notebook. Runtime figures are for an RTX 4090. Training used 4 H200s or 4 RTX 4090s.
- **Reading the table:** the filter adds about 4.4 points at 4k, and raising the filtered configuration to 10k adds another 8.4. The 10k run is the expensive one (LoMa-B timed out at that size). The paper does not isolate which of keypoints, filter or pairing explains how far a student pipeline gets.

### 4.2 FlexGlue, release and interface [V: repository README and release page, via subagent]

- Release v0.1 (pre-release, 26 Oct). Assets: `flexglue.pth` **541 MB** (download URL `https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue.pth`; sha256 `d7371f74…0068`), ONNX descriptor (343 MB), ONNX matcher in fp32 (180 MB) and fp16 (94 MB), early-stop variants, and `DINOv3_LICENSE.md`. Exact byte counts not confirmed.
- Code MIT. **Weights are mixed:** the DINOv3 backbone inside `flexglue.pth` is under the DINOv3 licence; the matcher and descriptor heads are MIT; the optional RoMa v2 refiners are MIT.
- Python API: `FlexGlue(weights=..., mp=..., ...)`; the `weights` argument takes a local path or URL. `matcher.match(inputs0, inputs1, sparse=True)` returns matches indexing both images' keypoints, plus `covisibility_score` (probability the images show the same place), `is_covisible` when a threshold is passed, and `stop_layer` for early exit.
- Constructor options: `mp` default `"float16"` (so **T4 is fine**; bf16 is not the default), `filter_threshold` 0.1, `max_distance_px` 3.0, `min_covisibility` 0 (off), `early_stop_decay` None (off), `describe_resize` 512×512, `refine` False. **Keypoints must be in corner coordinates (COLMAP convention).** Early stop has no batch support. A call with zero or one keypoint must be tested.
- README example uses `min_covisibility=0.8, early_stop_decay=0.2`; the paper's §4.1 says t = 0.9 and decay γ = 0.9. **These conflict or use different names; the filter settings are tuned on validation, not copied.**
- **No hloc or COLMAP integration code is released** (checklist items unchecked). We write the glue from matches to a COLMAP database ourselves. Install needs `torch>=2.0`, `numpy`, `opencv-python`, `matplotlib`, and the latest LightGlue for its detectors.

### 4.3 DINOv3 licence, verified terms [V: `DINOv3_LICENSE.md`, via subagent; Last Updated Aug 19 2025]

- Non-exclusive, non-transferable, royalty-free grant to use, reproduce, distribute and modify.
- If you distribute the materials, you must do so under the same agreement and **include a copy of it**. If you publish research results using them you must acknowledge the use.
- Use restrictions: trade-control laws, no reverse engineering, no military/warfare/nuclear/weapons use. No field or geography restriction beyond that; **competitions are not mentioned**. Meta may modify terms; the licensee indemnifies Meta; the licence ends on breach.
- **Consequence:** uploading `flexglue.pth` as a Kaggle dataset is a distribution. Include the licence text with it, and keep the dataset private to the team where possible. Whether that satisfies the competition's "freely and publicly available" external-data rule is a rules question I cannot settle; it is a day-1 check (section 12, R1).

### 4.4 The winner (ns64), verified facts [V: its README and REPORT, via subagent]

- 13 training folders: `ETs, amy_gardens, fbk_vineyard, imc2023_haiper, imc2023_heritage, imc2023_theather_imc2024_church, imc2024_dioscuri_baalshamin, imc2024_lizard_pond, pt_brandenburg_british_buckingham, pt_piazzasanmarco_grandplace, pt_sacrecoeur_trevi_tajmahal, pt_stpeters_stpauls, stairs`. (Revision 2's validation sets used 7 of these.)
- Pipeline: pair shortlist from four retrievers (MASt3R-ASMK, MASt3R-SPoC, DINOv2, ISC), MASt3R matching (512 px, `fast_reciprocal_NNs`) with extra ALIKED and SuperPoint keypoints (4k each) matched through MASt3R, RANSAC verification, COLMAP mapping. Two T4s are used by running dataset subsets in parallel (`torchrun --nproc_per_node 2`). No rotation handling. No pre-clustering in the final run.
- Results: private 56.00 / public 52.64. Local per-dataset: `amy_gardens` 40.65, `fbk_vineyard` 72.09, `ETs` 59.46, `stairs` 15.89. A variant with ALIKED(4k)+DaD(4k) scored 52.41 / 55.31 (public/private). Pre-clustering lowered private to 50.93 (`fbk_vineyard` 72.09 → 47.25). GLOMAP, coarse-to-fine matching, monocular-depth filtering and a VGGT tracker did not help (VGGT timed out).
- **No wall-clock times and no Kaggle notebook link are published.** The repository states no licence and defers to the upstream licences (SuperPoint's is restrictive; MASt3R is CC BY-NC-SA 4.0 with training-data conditions).
- Setup: Python 3.11 with `uv`; ASMK and `curope` wheels must be built from `naver/mast3r` before `uv sync` will succeed.

---

## 5. Primary method: architecture

All stages run per dataset folder, as in the winner's notebook. Stage names are used in the experiments.

**S0. Folder setup.** Read images; read EXIF or estimate intrinsics as the baseline does. Decide the **pair budget** for the folder from the measured pair time (section 8).

**S1. Keypoints (once per image).** Detect up to 10,000 keypoints once and keep them sorted by detector response with stable IDs. The cheap pass uses the first 4,096; the upgrade uses all 10,000. Detector candidates: **DaD** (MIT code; weights location not stated in its README, check), **ALIKED** (BSD-3, the detector FlexGlue's README uses, weights shipped with LightGlue), SuperPoint (restrictive Magic Leap licence, use only if a test shows a clear gain). Compare these at 4k on validation before choosing; the paper's Table 9 shows no large spread (65.7 to 66.6 between SuperPoint, DaD, RaCo). Convert to corner coordinates. **FlexGlue descriptor maps are computed once per image and cached** in GPU or CPU memory subject to the 16 GB limit.

**S2. Candidate pairs.** Small folders: exhaustive. Larger folders: top-k neighbours from frozen DINOv2-base global descriptors, symmetric, plus a reserve of two-hop neighbours so isolated views keep candidates. **The pair lists are identical for every matcher comparison.** The winner's four-retriever union and its extra ISC/ASMK assets are *not* required for the primary; if validation shows retrieval is the bottleneck, add one more list rather than all four. The exhaustive-vs-retrieved threshold is set from the pair budget, not from a fixed image count.

**S3. Cheap pass.** FlexGlue sparse matching of every candidate pair at 4,096 keypoints in fp16, with the pretrained covisibility score recorded. Pairs below the filter threshold are rejected before verification. Settings `min_covisibility` and early stopping are validation-tuned (section 4.2). Early stopping is evaluated as a separate time/score trade-off.

**S4. Allocator and upgrade pass (the team's model, section 6).** Rank pairs by predicted benefit per profiled upgrade-second, apply a per-image cap and a small fixed exploration quota for weakly connected views, and re-match the selected pairs at 10,000 keypoints. Matches from the upgrade replace the 4k matches for those pairs (keypoint IDs are canonical, so the database holds a single set per pair).

**S5. Geometric verification and mapping.** Verify with the same RANSAC settings as the baseline (pycolmap), write matches and two-view geometries into a COLMAP database via the official `h5_to_db.py` / `database.py` helpers [R2] (**deviation, recorded in M6:** the legacy helper fails on numpy 2 and writes the pre-4.0 schema, so the pycolmap database API is used; see docs/M6.md), then run the **multi-model incremental mapper** and bundle adjustment, as the winner does. Take each model as one candidate cluster; images in no model are labelled `outliers` with `nan` poses. One mapping call per dataset after all upgrades, not one per pair batch.

**S6. Output.** Write `submission.csv` in the sample format (header `image_id,dataset,scene,image,rotation_matrix,translation_vector` [V: the real `sample_submission.csv` has the `image_id` column, although the Submission-file page's example omits it; `image_id` is `<dataset>_<image name>_public` in the sample, so copy the sample's ids exactly]; rotation 9 values row-major, translation 3 values, `;`-separated, `nan` values and the `outliers` label for unregistered images [V: Submission-file page]). Materialise a full, schema-checked CSV after the cheap pass and **atomically replace** each folder's rows as upgraded results complete (section 8).

**Why this ordering.** The cheap pass makes a valid submission by itself; the upgrade only spends spare time where it is predicted to help; a failure anywhere after S3 still leaves a submittable file. This is also why FlexGlue-4k is the first fallback.

---

## 6. The trained component: keypoint-budget allocator

### 6.1 Purpose
Decide which candidate pairs get the 10k-keypoint upgrade within a time budget. The paper shows 10k is much better than 4k, and that a heavy matcher at 10k can time out; spending 10k everywhere is the expensive baseline. A model that predicts which pairs actually benefit saves time and is a clearly attributable learned component for "your own model".

### 6.2 Target (label)
For a training pair, replay matching at 4k and at 10k on the same graph. Label **positive** if the upgrade yields additional usable support: at least three new, distinct observations on tracks that are geometrically consistent with the ground truth, span at least three views of one ground-truth scene, and pass a predetermined reprojection tolerance when checked against independent anchor views. [G6; this is the outside review's definition; my reading is that it is plausible but untested.] Rules:
- Leave the edge out of the anchor reconstruction when forming its training tracks, and count each physical observation once.
- Mask pairs without testable geometry (unknown intrinsics, near-zero baseline, no GT pose) and record the masked fraction.
- **Train on the actual retrieved population**, including pairs that are easy, rejected or low-degree; random cross-folder negatives would make the task artificially easy.
- Fallback label if the track-based one is too sparse: increase in GT-consistent verified inliers above a threshold.

### 6.3 Features (available before the upgrade)
Covisibility score from FlexGlue; retrieval rank and similarity; 4k verified inlier count and ratio; inlier grid occupancy; median parallax where observable; endpoint degrees and triangle support in the cheap graph; image-pair statistics such as keypoint-response distribution. **Excluded:** IDs, paths, raw dimensions or anything that fingerprints a source folder, GT cluster IDs, GT-derived features.

### 6.4 Model and training
Ridge-regularised logistic regression (scikit-learn), fitted on CPU after labels are cached. Compare against: random upgrades, upgrade by highest 4k inlier count, upgrade by lowest degree, uniform extra 4k pairs, and FlexGlue's own covisibility score used directly as the ranking. **The pretrained covisibility baseline is the strong control: if the allocator does not beat it, we report that honestly.**

### 6.5 Validation (leave-one-source-group-out)
- Many of the 13 training folders are derived from the same landmarks (the `imc2023_*`, `imc2024_*` and `pt_*` folders share sources) and some combine several landmarks. **Split by source group, not by folder**, and deduplicate by landmark before mining pairs or generating labels. Inventory the mounted train labels, thresholds and finite poses first.
- Hold out at least two diverse source groups as a locked final check if coverage permits. Within the rest, use leave-one-group-out predictions with inner-group selection of penalties, thresholds and pair caps. Normalisation, hard-negative selection and calibration are fitted on training folds only.
- Report calibration, precision at the actual budget and recovered views per minute, not just AUC.

### 6.6 "Own model" framing and its risk
The allocator is a learned decision component trained by us on competition training data, inside a pipeline of pretrained models. It is not a new network. **The instructor has not been asked whether this satisfies "your own model".** The honest report distinguishes three results: the unchanged baseline, frozen FlexGlue (not our model), and frozen FlexGlue plus our allocator. If the allocator adds nothing measurable, we report that and the submitted score is credited to FlexGlue and its authors. Escalation if the instructor requires a larger trained component: a learned fusion or reranking head on top of frozen features, still on CPU.

---

## 7. Fallback ladder

| Rung | Pipeline | When it is used | Reference |
|---|---|---|---|
| 1 (primary) | FlexGlue 4k cheap pass + allocator-chosen 10k upgrades + filter + COLMAP | all day-1 gates pass and the allocator beats its controls | 74.07 for fixed 10k [V]; ours unmeasured |
| 2 | Frozen FlexGlue 4k + filter + COLMAP (S0–S3, S5, S6 only) | allocator fails, or the 10k upgrade does not fit the time budget | 65.65 [V], authors' pipeline |
| 3 | FlexGlue first pass + **MASt3R rescue** (ranked anchors, crop or upright retry, 2D–3D registration into the existing map) | the loss audit (section 10, E2) shows many recoverable unregistered images that FlexGlue also misses | unmeasured; the winner's own coarse-to-fine attempt failed [V] |
| 4 | Unchanged ns64 reproduction | FlexGlue cannot be packaged, or as the required baseline in every case | 52.64 public / 56.00 private in 2025; ongoing score of a reproduction unmeasured [E: 54–56] |
| 5 | xtcpete's 4th-place notebook (RDD + LightGlue) | ns64 cannot be made to run | 47.88 private in 2025 [R2] |

### 7A. Score-first fallback protocol (the leaderboard score is the first priority)

The ladder above lists fallbacks by pipeline. When time is short, **what you ship is decided by board score, and the course checklist is satisfied alongside, not before.**

**Principle.** At every moment there is one *selected notebook*: the highest-scoring version that has completed a full hidden-set scoring run on the board. New work replaces it only if its board score is higher. A notebook that has not been scored is never the only candidate near the deadline.

**Candidates ranked by evidence for score (best first)**

| Rank | Configuration | Why it ranks here |
|---|---|---|
| A | FlexGlue + filter, with as many 10k-keypoint upgrades as the time guard allows, ranked by the best available ranker (the trained allocator if it beats the heuristics, otherwise rank B's heuristic) | Closest to the paper's 74.07 [V] while staying inside 9 h |
| B | Same as A, but the upgrade ranking is a hand-set heuristic (for example highest 4k verified inliers or covisibility score), no training | Same score mechanism with no model-building risk; the allocator may add little for score and mostly serves the course's "own model" requirement [E] |
| C | FlexGlue + filter at a fixed 4k–6k budget | 65.65 at 4k [V], authors' pipeline; cheapest scored result |
| D | C plus the MASt3R rescue pass | Only if the loss audit (E2) shows recoverable misses; unmeasured |
| E | Unchanged ns64 reproduction | About 54–56 [E]; kept for the course, not for score |
| F | 4th-place notebook | 47.88 in 2025 [R2]; last resort |

**Build order for score (this overrides the step order in section 14 where they differ)**
1. **Frozen FlexGlue (rank C) goes onto the board first**, before the winner is reproduced. It is the largest known jump from the 54–56 range and the lowest-risk way to learn what a real pipeline scores here.
2. **In parallel, the second person reproduces ns64, time-boxed to one day of effort.** The reproduction is needed for the course but does not raise the leaderboard score. If it will not run in that time, use the 4th-place notebook or an audited public copy of the winner as the documented baseline.
3. **Spend the spare time budget on 10k upgrades (rank B)** with the heuristic ranker. This gives most of the possible score gain without waiting for the allocator.
4. **Swap in the allocator (rank A) only if it beats the heuristics** at equal wall time on the locked groups.

**Cheap score levers, tested before any new component** (each is a configuration change, measured against the same pair lists): keypoint budget (4k → 6k → 10k; the paper's +8.4 came from raising it [V]); filter threshold and early-stop settings; detector (the paper's Table 9 shows SuperPoint 66.6, DaD 65.7, RaCo 66.6 at 4k [V]); exhaustive pairs on small folders; two-hop pairs for isolated views; a single 90° retry on failed anchors; early stop to buy time for more upgrades.

**Protecting the score**
- A run over 9 hours scores nothing. Keep the time guard, interruptible mapping subprocesses and the atomic CSV (section 8), and keep every scored notebook version.
- Local and board scores diverged in 2025 [R2], so decide only on locked groups and confirm on the board; do not tune on the board.
- Do not submit a new notebook as the sole candidate in the last days.

**Unknown deadline policy (in force until a date is known).** Treat the deadline as possibly about 3 weeks away [E: a worst-case guess, not information], so every stage must reach the board as early as it can. Concretely: (1) the selected-notebook rule above always holds, so stopping at any point leaves the best finished result; (2) stages are never held back to be bundled together; (3) at the start of each week, ask the instructor or classmates for the date and re-plan if it appears; (4) if the date turns out to be later, the later stages (rank A, rescue pass, ablations, bonus) are added in the order of section 7A, and nothing already built is thrown away.

**Time-based triggers (T = the deadline, to be filled in once it is known)**
- **T − 5 days: freeze features.** Only bug fixes and configuration changes after this.
- **T − 3 days: the final candidate has been submitted.** A hidden run can take up to 9 h plus queueing, and a failed run needs a retry. Assume about two full candidate evaluations per day [E]; the limit is 5 submissions per day [R2].
- **T − 1 day: last confirmation or resubmission only.** The remaining time goes to the report.
- **If frozen FlexGlue (rank C) does not land near its reference after the first scored run** (the plan's working threshold is about 60, my estimate), stop building and diagnose pair lists, detector and mapper settings against the 65.65 reference before adding anything.
- **If the 10k upgrades do not fit the time limit**, lower the fixed budget to 6–7k instead of cutting the filter.
- **If a new version scores below the selected notebook**, keep the selected one and note the result for the report.

Which score the course compares across groups (best board entry or the report figure) is still unanswered; ask in section 14. I assume the best board entry.

**Why not the earlier options.** The RoMa v2 rescue pass (revision 3's Option 1) ranks below FlexGlue because no source compares it with the alternatives on this winner's failures, and packaging it needs a full offline fp32/fp16 path and a dense-to-sparse track conversion [G6]. The MASt3R-only rescue pass (revision 3's Option 2) is rung 3. RoMa v2 is reconsidered only if it wins on the same held-out failures per marginal wall-minute. Pure feed-forward pose models (VGGT, Depth Anything 3, MapAnything, π³) stay out of the primary notebook: VGGT timed out for the winner and did worse on the leaderboard for another top-10 team [R2], and recent papers say bundle adjustment is still needed [V: summaries only]. Glob3R (inference code still marked unreleased [V]) and BLASt3R (no code found [V]) are not usable.

---

## 8. Time budget and safety rules (the 9-hour limit is a hard cliff: a run over 9 h gets no score)

**Hidden-run arithmetic** [E: break-even scenarios, not benchmarks]. Let B be the measured wall time of the reproduced ns64 notebook. The primary *replaces* first-pass matching, so add nothing for MASt3R matching.
- Cheap pass: 12,000 unique pairs × 0.6–1.2 T4-seconds ÷ 1.5 effective GPUs = 1.33–2.67 h.
- Extraction and I/O: 0.5–1 h. Verification, mapping and CSV: 1.5–2.5 h.
- **Cheap-pass total: 3.33–6.17 h.**
- Upgrades: up to 1,200 pairs × 1.5–3 s ÷ 1.5 plus 5–10 min overhead = 0.42–0.83 h.
- **Total: 3.75–7.00 h.** If the projected p95 on workload-shaped validation is above 8 h, cut the pair budget, the upgrade count or both. The pair count, per-pair times and number of upgrades are placeholders until measured.

**Rules for the notebook**
1. Time the complete per-pair path including data transfer. Measure peak GPU memory at both keypoint counts. Balance the two GPUs by estimated pair count. Cap CPU threads; reserve the last hour. Cache inputs on disk.
2. Phase order: all folders get a cheap-pass result first; only then does the upgrade phase run, in order of predicted benefit per second.
3. Run long mapping or refinement calls in **interruptible subprocesses**. A guard that only checks the clock before a long call cannot stop it.
4. Write a schema-checked full `submission.csv` right after the cheap pass, then replace folders' rows atomically as upgrades complete. Terminate workers early enough for the notebook to finish normally; a file written inside a timed-out notebook does not count.
5. A folder keeps its cheap-pass result if its upgrade is skipped, fails, or registers fewer images.
6. Large folders can leave one T4 idle during bundle adjustment; budget for that.
7. Record submit-to-score time for every leaderboard submission. It is an upper bound on run time (it includes queueing and metric time up to 60 minutes [R2]). Kaggle probably shows no hidden-run logs (Unverified).

---

## 9. Compute ledger

Count two T4s allocated for one hour as **two physical GPU-hours**, including idle mapping time. All numbers are [E] allowances to be replaced by measurement. Allocator fitting is CPU-only.

| Allocation | Physical GPU-h | Basis |
|---|---:|---|
| Reproduction, baseline caches and validation | ≤ 30 | one hidden run ≤ 18, plus two 3-wall-hour dual-T4 cache and profiling blocks; CPU mapping replays reuse cached matches |
| Primary: allocator training data | ≤ 8 | about 8,000 sampled pairs at 4k and 10k (two 2-hour dual-T4 blocks) |
| Primary: development (packaging, held-out inference, scheduler and throughput controls) | ≤ 16 | four more 2-hour dual-T4 blocks |
| Rung 3 (MASt3R rescue), only if triggered | ≤ 14 | three 1-hour label batches plus two 2-hour validation blocks |
| Final hidden scoring and contingency | ≤ 32 | 18 for one full finalist, 14 for failed saves, extra validation or a shorter confirmation |
| **Cap** | **100** | primary alone ≤ 86 including reserves |

Stop experiments when the next allocation would overrun the ledger. Count save runs, failures and hidden scoring runs conservatively. Whether scoring reruns draw on weekly quota is Unverified; if they do, submissions rotate across both accounts and finalists drop from 4 to 2.

---

## 10. Experiments

Every run reports, per dataset: official score, mAA, clustering score, registered images, outliers, strict-threshold accuracy, memory and wall time per stage. Freeze detector, pair files, input order, camera model and RANSAC seeds for each paired contrast. Rerun unchanged databases and changed databases with at least three matched mapper seeds (CPU). Report paired dataset deltas, median and range over seeds. Decisions use the dev groups; the locked groups are scored once after freezing; the leaderboard is for finalists only; **never tune on the leaderboard.**

| ID | Question | Change |
|---|---|---|
| E0 | Is the metric as the code reads? | CPU toy check of the association rule; confirm scorer arguments |
| E1 | Can we reproduce ns64, and how noisy is a rerun? | Unchanged notebook, twice on dev groups, twice on the board |
| E2 | Where does the baseline lose score? | Loss audit per dataset, below |
| E3 | Does frozen FlexGlue at 4k beat ns64 on the same pair lists? | Swap matcher only; filter off and on |
| E4 | Detector choice | DaD vs ALIKED (vs SuperPoint) at 4k on the same pairs |
| E5 | Pair source | exhaustive vs DINOv2 top-k vs top-k plus two-hop; also compare against ns64's retrieval lists at equal pair count and time |
| E6 | Does 10k help in our pipeline, and what does it cost? | Fixed 10k on all pairs where it fits, vs 4k; wall time and memory |
| E7 | Does the allocator add value? | Same candidate pool and the same time budget: allocator vs random vs degree heuristic vs covisibility-score ranking vs uniform extra 4k pairs |
| E8 | Filter and early-stop settings | `min_covisibility` grid; early stop as an independent time/score trade |
| E9 | Mapper variance | rerun the mapper on unchanged databases (null control) and with changed databases |
| E10 | Rotation | one evidence-selected 90° retry on failed anchors vs another unrotated anchor at equal time; round-trip coordinate checks |
| E11 | Run time | stage timings; projected p95 on workload-shaped validation; submit-to-score time of every submission |
| E12 | Bonus (section 13) | NVS-NAR-IQA matchability study |
| H1 | PDF hedge | CPU SIFT/ORB + homography/fundamental-matrix row |

**E2 loss audit (diagnostic, no new matching).** For each training dataset record score, both metric terms, scene confusion, registered true positives, fragmentation, true outliers accepted, and the aligned centre-error CDF at the scored thresholds. Compute three counterfactuals separately and do not add them: (i) remove wrong-scene members from each cluster while keeping its frame, (ii) replace registered members' poses with GT in the common frame, (iii) give correct poses and labels only to currently unregistered in-scene images. If (iii) is small, a rescue-style pass has little room on that folder and rung 3 stays off.

**Decision rules.** A change counts only if the locked mean official-score delta is positive and larger than the largest unchanged-database seed swing on that evaluation, the median group delta is positive, and the time cap is met. If two choices are indistinguishable, take the cheaper. Kill the **allocator** if it fails to beat the strongest fixed scheduler (including the covisibility-score control) at equal wall time beyond mapper noise. Kill the **platform** separately (fall to rung 2 or 4) if a compliant offline 4k FlexGlue run does not fit the time limit or underperforms the reproduced winner on held-out score after parity checks. A good frozen result is a valid submission and is credited to its authors. Local and leaderboard scores diverged in 2025 (6th place: 58.64 local vs 46.6 board) [R2], so no final claim without a leaderboard confirmation, and report both.

---

## 11. Score targets and what we claim

- **T0, reproduce:** an unchanged ns64 copy scores ≥ 51 on the ongoing board. [R2; whether 54–56 is the expected value is my inference from the 54.05–56.53 cluster; whether those entries are runs of that notebook is Unverified.] Log notebook versions, dependency hashes and the actual board score rather than calling an arbitrary result an exact replication.
- **T1, frozen FlexGlue 4k + filter:** published reference 65.65 [V], authors' pipeline. A shortfall against it is itself a finding.
- **T2, our method:** published reference for fixed 10k with filter is 74.07 [V]. **No defensible interval for our trained allocator exists yet.** The leaderboard's top score is 77.90 and no source shows how it was reached.
- We do not give point predictions. The reference numbers are what other people measured on their own pipelines.

---

## 12. Rules, licences and day-1 checks

**Rules-risk gates, to be settled before the 10k work (R1 to R5):**
- **R1. Weights in a code competition.** `flexglue.pth` contains a DINOv3 backbone under Meta's licence, which requires the licence text to travel with any redistribution and an acknowledgement in publications [V]. The competition requires external models to be freely and publicly available. FlexGlue's weights are public on GitHub, but the Kaggle dataset upload is a distribution. Mitigation: include `DINOv3_LICENSE.md` with the dataset, keep it private to the team, cite the licence in the report; check the competition rules page after acceptance, and ask on the forum if unclear.
- **R2. Offline loading.** Confirm `FlexGlue(weights="/kaggle/input/.../flexglue.pth")` loads with no network, and that LightGlue's ALIKED weights and DaD weights can be staged locally (DaD's weight source is not stated in its README [V]).
- **R3. T4 execution.** Confirm fp16 inference on a T4 at 4k and 10k, peak memory, per-pair time, behaviour with zero or one keypoint, and COLMAP corner-coordinate conventions.
- **R4. Ongoing-rules limits.** Confirm 9 h, internet off, GPU type and external-data wording on the accepted Rules and Overview pages.
- **R5. Quota.** Whether scoring reruns and dual-T4 sessions consume the 30 h weekly quota.

**What the ongoing competition's Rules page says [V: text pasted by the user, 2026-11-26].**
- **Limits:** 5 submissions per day; team size stated as "five (10)" (a typo; 10 per revision 2); no end date; data licence Apache 2.0, commercial use allowed; no prizes. Team mergers are done by the team leader and need the combined submission count to be at most 5 × days the competition has run (about 1,900 by my count [E], so this is not a constraint for us). Foundational rules add: register individually first, then confirm team membership by replying to the team notification; one Kaggle account per person; no private code or data sharing outside a team (public sharing on the competition forum or notebooks is allowed).
- **External data and models (rule 2.5):** allowed unless the host prohibits them, provided they are publicly available at no cost to all participants or meet a "reasonably accessible to all, minimal cost" standard. **FlexGlue, DaD, ALIKED and DINOv2 are free and public on GitHub, so this clause looks satisfied.** It is a good basis for R1, though the host decides and the DINOv3 licence has trade-control and end-use limits (section 4.3).
- **Open-source code (rule 6c, a new risk, R6):** "if open source code is used in the model to generate the Submission, then you must only use open source code licensed under an Open Source Initiative-approved license ... that in no event limits commercial use". Read literally, this favours the FlexGlue route (MIT code) and is a problem for the ns64 reproduction, whose MASt3R code and weights are CC BY-NC-SA 4.0 and whose SuperPoint licence is restrictive. The winner used both in the original competition, which had the same foundational rules, and no prizes are at stake here, but the exposure is real. **Whether the clause covers model weights (the DINOv3 backbone) rather than code is unclear.** Treat it as a question for the host: ask on the competition forum before relying on either licence, and keep the plan's fallback order in mind (the reproduction is for the course, FlexGlue is for the score).
- **Data security (rule 4b):** do not give the competition data, or derived caches that contain it, to anyone not in the competition. Keep team caches and datasets private to the team.
- **Still not stated on this page:** the notebook run-time limit, internet access and GPU options. Those must come from the Overview page's code requirements, which the pasted text does not include. **R4 remains open.**

| Artifact | Licence and status |
|---|---|
| Competition images, labels, scorer | Use through the rule-accepted Kaggle mounts; scorer from `eduardtrulls/imc25-utils`. Treat team-derived caches as competition-derived data. |
| FlexGlue code / weights | Code MIT; DINOv3 backbone under Meta's licence (section 4.3); matcher and descriptor heads MIT [V] |
| DaD | MIT with exceptions for third-party detectors; weights source not found [V] |
| ALIKED / LightGlue | BSD-3-Clause / Apache-2.0 [R2][G6] |
| DINOv2-base (retrieval) | Apache-2.0 [G6] |
| MASt3R, ASMK, SPoC (reproduction only) | CC BY-NC-SA 4.0 with training-dataset conditions; use the winner's attached assets; no republishing [R2][G6] |
| SuperPoint | Magic Leap academic/noncommercial licence; avoid mirroring [G6] |
| ns64 notebook and repo | No licence stated; defers to upstream [V] |
| RoMa v2, VGGT | Not used in the budgeted notebooks |

Acknowledge all external code in the report (the course also asks for an AI-assistance disclosure).

---

## 13. Compatible items from the CampusVision PDF

Adopted where they do not conflict with `Instructions.txt` (its ban on pretrained end-to-end systems is **not** adopted):
- A **classical reference row**: SIFT and ORB with OpenCV matching and RANSAC, comparing homography with fundamental-matrix estimation, on the dev datasets, CPU only (about one person-day).
- **Extra metrics** alongside the official score: ARI of predicted scene clusters, and outlier precision, recall and F1.
- **Qualitative evidence**: an actual sparse reconstruction with cameras, plus failure cases.
- **Deliverables:** README, requirements file, individual-contribution statement, reproducibility checklist.

**Optional bonus (NVS-NAR-IQA, section E12).** Question: when the reference is not pixel-aligned, does geometric matchability to the reference predict which rendering humans prefer? Use FlexGlue's covisibility score and verified inlier counts, plus MASt3R if available, on the dataset's triplets, scored as agreement with the human choice with bootstrap intervals, against LPIPS/DISTS/SSIM from `pyiqa`. No training, about 2 GPU-hours. The dataset is behind a request form; its size, poses and aligned/non-aligned flags are Unverified. Run only after the primary is frozen.

---

## 14. Ordered work for two people (relative; the deadline is unknown)

Any prefix of this table leaves a submittable result. **Where this table and section 7A differ, 7A wins: frozen FlexGlue is scored before the winner is reproduced (step 3 before step 1 for the pipeline owner), and the reproduction runs in parallel and time-boxed to one day.** Roles are a proposal: Yesaullah owns the pipeline, Murtaza owns evaluation and the allocator.

| Step | Yesaullah | Murtaza | Result |
|---|---|---|---|
| **0** (no GPU) | Accept the rules; form the Kaggle team before anyone submits or shares code; copy the winner's notebook without running it | Request NVS-NAR-IQA access; read the accepted Rules and Overview for code limits and the external-data rule; download the FlexGlue release and DINOv3 licence; draft the instructor question below | Team exists; R4 settled |
| **1** | Save run and first scored submission of the unchanged ns64 notebook (only original inputs, document every compatibility change). If it cannot run: build pinned wheels from audited sources, else switch to the 4th-place notebook | CPU scorer set-up; E0 toy check; reproduce the `ETs` example from the winner's README; cold offline-save timing | **Reproduction on the board** (or documented fallback) |
| **2** | Cache the winner's graph, poses and stage costs; measure B | E2 loss audit on training data; inventory source groups and usable GT; smoke-test FlexGlue (R1–R3): fp16 on T4, offline weights, sparse mode, database integrity | **Go/no-go for rung 1**; R-gates settled |
| **3** | Build the 4k frozen FlexGlue notebook (S0–S3, S5, S6) with the time guard and atomic CSV | Build allocator labels and the source-group split manifest | **Rung 2 scored on the board** |
| **4** | Add the 10k upgrade path and the scheduler; profile time and memory | Fit and cross-validate the allocator; run the paired ablations (E4–E10) | Strongest complete notebook versioned |
| **5** | Refit the selected policy on all eligible groups, freeze, score finalists, repeat the final run | Report, tables, figures, bonus experiment if time | Best scored version, plus the separately identified team-trained result |

**Draft question for the instructor (send before step 4):**
1. "Our plan reproduces the 1st-place IMC 2025 solution as the baseline, then builds on a newly published matcher (FlexGlue) and adds a small model we train ourselves that decides where to spend extra compute. Does that count as 'your own model', or must the model itself be a new or fine-tuned network?"
2. "What is the deadline, and is the compared score our best ongoing-leaderboard entry or the figure in the report?"

---

## 15. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| FlexGlue cannot be packaged offline or its DINOv3 terms are unacceptable under the competition rules | Unknown | R1–R3 day-1 checks; fall to rung 3 or 4 |
| 10k keypoints do not fit the time limit on T4 | Medium (LoMa timed out at 10k) | Allocator, pair budget, time guard, atomic CSV; fall to rung 2 |
| Our pipeline scores well below the paper's 65.65 / 74.07 (unknown pair selection, hardware, mapper settings) | Medium | E3 and E5 isolate it; report the gap |
| Other groups use frozen FlexGlue, so it does not differentiate us | Likely [my inference] | the 10k budget and allocator are the differentiators; weekly leaderboard check |
| The allocator adds nothing over simple schedulers or the covisibility-score ranking | Medium | strong controls (E7); honest null result, still a reportable finding |
| Allocator labels are noisy (unknown intrinsics, ambiguous poses, look-alike scenes) | Medium | mask uncertain pairs, report label yield, fallback label |
| Local gain does not transfer to the leaderboard | Medium | locked groups, repeated final runs, report both |
| The instructor does not accept the allocator as "your own model" | Unknown | ask in step 3; escalation in section 6.6 |
| Quota consumed faster than planned | Medium | ledger in section 9; cached replays on CPU; rotate accounts |
| The ongoing competition's limits differ from the assumed 9 h / offline / T4 | Low | R4 |

---

## 16. Report outline (CVPR template, 8 pages plus references)

Abstract and introduction; related work (IMC series and top-10 solutions, sparse and dense matchers including FlexGlue, SfM, disambiguation); task and metric; baseline and reproduction (Table 1: ours vs published); error analysis (E2); method (pipeline figure, allocator, algorithm box); experiments (main results with mAA and clustering reported separately on dev, locked and leaderboard; ablations E3–E10; run time); NVS-NAR-IQA study; limitations and conclusion. Supplement: classical SIFT/ORB reference, ARI and outlier P/R/F1, reproducibility checklist, contribution statement, acknowledgements for all external code and the DINOv3 notice.

---

## 17. Everything I could not verify

0. Hidden test folder names and sizes (the total is about 1,300 images per the Data page). The ongoing competition's pages (via the Kaggle command-line tool, 2026-11-26) include no code-requirements page, so the run-time, internet and GPU limits are still read only from the 2025 rules.
1. The ongoing competition's code limits and external-data wording; whether scoring reruns and dual-T4 sessions consume weekly quota; Murtaza's quota.
2. How the FlexGlue paper chose pairs and which detector, SfM tool and Kaggle hardware its IMC runs used; whether the 74.07 transfers to a student implementation.
3. DaD's weight source; fp16 behaviour and per-pair time of FlexGlue and DaD on a T4; whether `weights=` loads offline with no hub or network call.
4. The methods behind 57.98 and above; whether the 71.68 and 77.90 entries use FlexGlue.
5. The metric association rule on the server; the ns64 notebook's real run time on the hidden set; whether an unchanged reproduction scores 54–56.
6. Whether the allocator's label definition yields enough usable positives, and whether training-set ground truth covers the needed pairs.
7. Whether the instructor accepts the allocator as "your own model"; the course deadline.
8. NVS-NAR-IQA details (size, resolution, poses, aligned flags).
9. All items tagged [R2] and [G6] were not re-checked today; in particular the licence table entries for ALIKED, LightGlue, DINOv2 and SuperPoint, RoMa v2's bf16 behaviour, and the review's metric-hash claim.
10. Novelty of using a learned keypoint-budget allocator inside a FlexGlue + COLMAP pipeline: my search covered a handful of queries only.

---

## 18. Sources

**Checked this session [V]**
- FlexGlue paper: https://arxiv.org/abs/2610.32976 (HTML: https://arxiv.org/html/2610.32976v1; Tables 5 and 9 read directly, other sections via summary)
- FlexGlue repository and release: https://github.com/cvg/FlexGlue and https://github.com/cvg/FlexGlue/releases/tag/v0.1
- DINOv3 licence: https://raw.githubusercontent.com/cvg/FlexGlue/main/DINOv3_LICENSE.md
- DaD: https://github.com/Parskatt/DaD
- Winner's repository: https://raw.githubusercontent.com/ns-rokuyon/kaggle-image-matching-challenge-2025/main/README.md and https://raw.githubusercontent.com/ns-rokuyon/kaggle-image-matching-challenge-2025/main/REPORT.md
- Kaggle leaderboard and quota APIs; competition: https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing
- IMW 2026 workshop page: https://image-matching-workshop.github.io/
- RoMa v2: https://arxiv.org/abs/2511.15706; Glob3R: https://arxiv.org/abs/2607.09225; BLASt3R: https://arxiv.org/abs/2609.05210
- Outside review (not independently verified): `PLAN_review_GPT-6.md`

**From revision 2 [R2]:** Kaggle rules and evaluation pages, `eduardtrulls/imc25-utils`, the 2025 top-10 write-ups, the 4th-place notebook, the NVS-NAR-IQA page (source keys in `PLAN_rev2_backup.md`, section 10).
