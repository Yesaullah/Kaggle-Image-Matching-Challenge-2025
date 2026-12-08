# Experimental Plan

All experiments are **proposed only**. Each needs separate approval, and every Kaggle push or submission also needs the user's explicit go-ahead with the exact command (standing project rule). Pilots reuse existing Kaggle outputs and the existing arms-kernel builder (`scripts/build_m11_arms.py`, CPU, no GPU quota). Nothing is downloaded locally.

## Proof-of-Concept Experiments

| ID | Title | Candidate | GPU | Order |
|---|---|---|---|---|
| EXP-001 | Resolution-aware keypoint budget on cached 4k matches | B1 | 0 (CPU kernel) | 1st (start day 1) |
| EXP-002 | Final-BA hardening + small-folder global mapper on saved 4k models | B2/B3 | 0 (CPU kernel) | 1st, parallel |
| EXP-003 | Conservative split with harm bound on all 13 folders | D | 0 (CPU kernel) | 1st, parallel |
| EXP-004 | Fragmentation-triggered 10k on cached 10k matches (admit-all, both seeds) | C | 0 (CPU kernel) | 2nd (after M14 score) |
| EXP-005 | Confirm the B1 winner with a real FlexGlue re-match at the chosen K | B1 | ≈ 2–4 physical GPU-h | only if EXP-001 passes |
| EXP-006 | Hidden bundle submission + seed re-draws | A + winners | rerun ≈ 3 h each | after the grading rule is confirmed |

## Distinguishing Hypotheses

- **EXP-001 (H-08).** If small-image folders (ETs, vineyard) gain mAA with K ≈ 2048 while PT/church/dioscuri stay within seed noise, density drives accuracy and B1 ships. If every folder loses, matches are the limit, not localisation: drop B1, which raises C/D.
- **EXP-002 (H-03).** A gain over COLMAP's own final BA would show unexploited pose error. No change confirms the adversarial O7 critique. Global mapper wins on folders ≤ 30 images would back the verifier's small-bag reading of [C104].
- **EXP-003 (H-10).** Vineyard/haiper gains with no single-scene folder split would make D viable. Any false split of amy, lizard, PT or church rejects the rule.
- **EXP-004 (H-09).** If the trigger fires only on stairs/amy/lizard-type folders and gains on both 10k seeds, C is viable. If it fires on PT or ETs, or the gain depends on one seed, C is rejected. The M14 hidden score is read first.
- **EXP-005.** Tests whether the prefix-filter approximation equals real re-matching at K.
- **EXP-006.** The bundle's hidden score vs 68.04, and the hidden noise from re-draws.

## Methodology

**EXP-001.** Add an arm kind to the arms kernel. For each image with native long side L, use K(L) = 4096 if L ≥ 1000, else round(4096·(L/1024)²) clamped to [1024, 4096]. Also test fixed K ∈ {2048, 3072} on all images. Keep only matches whose two keypoint indices are < K of their images. Covis gate 0.7, verification 4 px and mapper settings are unchanged, with seeds 0 and 1. Score with the official metric per folder; compare against k4s0/k4s1 (same seeds) with `scripts/results_table.py`. Report mAA and clustering separately, as in [C007].

**EXP-002.** Load each 4k-seed-0 model and run 1–3 rounds of retriangulation (`IncrementalTriangulator`), then a global BA with a Cauchy/soft-L1 loss, filtering observations above 2–4 px reprojection error. Optionally add focal/k1 priors via pose-prior BA options. Accept per folder only if the registered set is unchanged and the mean reprojection error is not worse. Score before and after. Separately, run `pycolmap.global_mapping` on folders with ≤ 30 images (ETs, stairs, haiper) and score.

**EXP-003.** Build each submitted model's image–track graph with weights 1/(L−1) (as in the 1 Dec note). Propose 2-way cuts by spectral bisection and accept only if: both sides have ≥ 12 images with internal tracks; the cut weight is ≤ 1–2% of the smaller side's weighted degree; and both sides re-register stably in a two-model re-run. Thresholds are frozen *before* scoring. Score all 13 folders. Report every folder where a split fired.

**EXP-004.** From the existing arms (k4s0/1/2, k10up, k10s1), apply the trigger to the 4k result: registered fraction < 0.85, or largest model < 0.6 of the registered images. Take 10k only for triggered folders and only if the 10k remap passes geometric acceptance (registered set ⊇ 4k set, reprojection error not worse), never on count or for `partial`. Report the admit-all mean on both 10k seeds.

**EXP-005.** Re-match the 13 train folders with FlexGlue at the per-image K from EXP-001 (GPU, using the existing m5/m13 match builder pattern), map on CPU, and compare with the EXP-001 prefix arm.

**EXP-006.** First confirm the grading rule from the course rubric / instructor, and how Kaggle displays the team score. Then submit (1) the bundle of every pilot that passed, and (2) up to 3 M8 seed re-draws on spare daily submissions. Each submission needs explicit approval.

## Resource Requirements

| ID | Data / models | Compute (estimate) | Cost |
|---|---|---|---|
| EXP-001 | Competition train data + imc-m3-builder + imc-m5-match outputs (team-private, already on Kaggle) | CPU kernel ≈ 2 × 4.7k s mapper per arm pair ([C504]); ≈ 4–8 h wall | 0 GPU, no money |
| EXP-002 | imc-m11-arms-a outputs or a re-map of k4s0 | CPU ≈ 2–4 h | 0 GPU |
| EXP-003 | imc-m8-run submission + reconstructions (re-map needed if models were not saved) | CPU ≈ 1–3 h | 0 GPU |
| EXP-004 | imc-m11-match (10k) + arms outputs | CPU ≈ 4–8 h (10k mapper 7.3 s/image on triggered folders only) | 0 GPU |
| EXP-005 | Same as EXP-001 | ≈ 1.2–2 h wall on T4×2 ≈ 2.4–4 physical GPU-h (from 6.7–7.4 pairs/s, 54k pairs [C505]) | GPU quota only |
| EXP-006 | Final notebook | ≈ 3 h hidden rerun per submission [C502]; quota charge unverified [C501] | ≤ 5 submissions/day |

Software: the existing pinned stack only (pycolmap 4.2.1, FlexGlue pin `99920296` [C001], DaD). No new packages or weights.

## Approval Requirements

- Each EXP-00x: user approval via `rc.py approve-experiment --slug imc-next-gains --id EXP-00x --by "<name>"`, plus the exact `kaggle_ops.py push …` command approved per push.
- EXP-006: each submission approved separately (5/day limit; never submit an exploratory arm last if the grade turns out to be latest/pinned).
- None of the experiments needs paid APIs, new licences or local downloads.

## Success and Failure Criteria

| ID | Success (promote) | Stop / reject |
|---|---|---|
| EXP-001 | Mean Δ ≥ +0.5 over the k4 seed average on both seeds, ETs/vineyard mAA up, no folder < −1.5 | Mean Δ < +0.3, or any folder < −2 on both seeds |
| EXP-002 | Mean Δ ≥ +0.3 with no folder < −1 (BA); global mapper beats incremental on ≥ 2 of 3 small folders | Δ within ±0.3 (null); any folder < −1.5 |
| EXP-003 | Vineyard or haiper +≥ 10 points; **zero** splits on single-scene folders | Any false split on a single-scene folder |
| EXP-004 | Admit-all mean Δ ≥ +0.6 on both 10k seeds; trigger never fires on PT/ETs | Gain carried by one seed or one folder; or M14 hidden ≤ 64 and the trigger fires on well-registered folders |
| EXP-005 | Real re-match within ±0.3 of the EXP-001 prefix arm | Gap > 0.5 (the approximation is invalid; re-run EXP-001 logic on real matches) |
| EXP-006 | Bundle hidden ≥ 68.5 (above the noise lower bound); re-draws estimate noise | Bundle < 67.5: revert to M8 lineage only |

Clean-up: kernel outputs stay on Kaggle and only results JSON/CSV are fetched with `--file-pattern` (project rule; local memory is tight).
