# Findings: next leaderboard gains for IMC 2025 Ongoing (research, 6 Dec 2026)

This is the short version. The full dossier is in this folder (00–13), and the evidence registry is `evidence.json`, with claim IDs in brackets. Nothing was implemented, pushed or submitted.

## Where we stand

- The board on 6 Dec: 77.90, 77.16, 70.42, **68.04 (us, 4th)**, 67.70 [C005]. We need +2.4 for 3rd and +9.1 for 2nd. M14 (strict 10k swap) is still pending.
- **Bottom line:** no option backed by evidence reaches +2.4 alone. The best realistic plan stacks several small, safe gains. The reviewer puts P(reaching 3rd within 2 weeks) at about 10–15% [C607, estimate]. The 77-point recipes are not public: there has been no public notebook since June, Kaggle pages were unreadable to our tools, and the FlexGlue repo has no IMC script [C002, C214, C202].

## What we learned (new, from our own data)

1. **10k keypoints make camera poses worse wherever registration does not change.** We split the train 10k-vs-4k arms into their two metric terms [C007]:
   - ETs: mAA −9.9, with 19 = 19 images registered.
   - PhotoTourism folders: −0.2 to −4.9.
   - Vineyard: −4.1.
   - 10k only helps where it registers more images: stairs, amy and lizard.
   - This is a plausible mechanism for the hidden −4.81: hidden had no stairs-like folder to offset the losses.
2. **Our detector upsamples small images.** DaD rescales every image so its long side is 1024 px (`imc/features.py:105`). ETs and vineyard are native 640 px, so their keypoints come from a 1.6× upsampled image [C008]. These are the folders where extra keypoints hurt most.
3. **Choosing the best of several mapper seeds is not worth it.** The oracle best-of-3 gains only +0.60 on train, and label-free selectors lose −0.1 to −0.2 [C006].
4. **The upstream FlexGlue fix is already in.** Our pinned commit is the upstream head [C001]. And the paper does not state its 10k recipe: no detector, covisibility gate or mapper [C004].
5. **pycolmap 4.2.1, already shipped, has GLOMAP, bundle adjustment and retriangulation APIs** [C003]. GLOMAP beats incremental COLMAP only on very small image sets [C104].
6. **The metric charges a merge of k scenes k times, and a split very little** [C602]. Clustering is already 100 on 11 of 13 train folders [C600], so label tricks have about zero headroom. Scene splitting is the exception (+3.85 oracle pool [C311]).
7. **Every hidden test is a full rerun of about 3 h** [C400, C502]. Single-run noise is at least 0.4 [C604], so one-at-a-time toggles tested on hidden cannot detect gains under about +1.

## Recommendation (ranked; the ranking is a close call)

| Rank | Option | Expected hidden gain (estimate) | Cost to test |
|---|---|---|---|
| 1 | **B: precision stack.** Use fewer keypoints on small or upsampled images (resolution-aware budget), harden the final bundle adjustment, and fall back to M8 per folder | +0.3 to +1.5 | free CPU kernels on cached matches |
| 2 | **A: submission policy.** M8 seed re-draws, *only if the grade uses the best score* | +0.3 to +0.5 | about 3 h rerun each, no engineering |
| 3 | **D: conservative scene split.** Split merged models, with a zero-false-split rule checked on all 13 folders | +0.3 to +1.0 | free CPU kernel |
| 4 | **C: 10k only for fragmented or under-registered folders.** Geometric acceptance, never a count-only swap | 0 to +1.2 | free CPU kernel (10k train matches are cached on Kaggle) |
| — | Rejected: a paper-style 10k re-attempt, feed-forward (DA3/MapAnything) rescue, medoid seed selection, 10k as a pose refiner, learned doppelganger classifiers, matcher ensembles, more calibration or verification tuning | see 05 › Rejected Solutions | |

## Do next (each step needs your approval)

1. **Confirm the grading rule:** best, latest or a pinned submission. This decides option A and the order of submissions.
2. **Read the M14 hidden score.** At ≥ 66 the count-swap rule was the main harm, so raise C. At ≤ 64, 10k harms good folders, so raise B.
3. **Run the three free CPU pilots in parallel:** EXP-001 (keypoint budget), EXP-002 (bundle adjustment hardening and the small-folder global mapper), EXP-003 (conservative split). Then EXP-004 (triggered 10k) depending on M14.
4. If EXP-001 passes, **confirm it with a real re-match** (EXP-005, about 2–4 GPU-h). Then **submit one bundle** of everything that passed (EXP-006).
5. Fix regardless of the plan: `runner.remap_one` can accept a cancelled (`partial`) remap as a folder replacement [C307].

## Limits of this research

- Semantic Scholar was rate-limited throughout. Kaggle discussion threads and write-ups were inaccessible, and the IMC2025 top-team details are second-hand.
- Hidden folder count and sizes are unknown. All gain figures are estimates.
- The keypoint-budget idea rests on indirect evidence: the mirror image of measured 10k damage. It has not been measured directly.
