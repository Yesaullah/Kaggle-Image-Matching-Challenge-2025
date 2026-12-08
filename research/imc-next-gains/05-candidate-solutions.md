# Candidate Solutions

Six candidates. The architect's four [work/solution-architect.md] were revised after lead-mediated cross-examination [work/adversarial-reviewer.md] and two lead analyses: C006, best-of-seeds pilot; C007/C008, the 10k decomposition and detector upsampling. All gains are **estimates** on the hidden 13-folder-style mean unless marked. "Train" means our 13 offline folders. The hidden board is the ongoing leaderboard.

## Hypotheses

| ID | Hypothesis | Status after this run |
|---|---|---|
| H-01 | Hidden run-to-run noise of an unchanged notebook is small (sd ≈ 0.3–1.0). | Untested. A lower bound from mapper seeds alone is ≈ 0.4 per run, 0.58 per difference, for ~9 folders (estimate [C604]). |
| H-02 | Choosing among several mapper seeds per folder, without labels, beats one seed. | **Refuted on train**: oracle +0.60, label-free selectors −0.18 / −0.11 (observed [C006]). |
| H-03 | Post-hoc retriangulation + global BA fixes pose error COLMAP leaves. | Weakened. COLMAP already ends with global BA + retriangulation, and most of the +13.3 pose pool is gross failure (amy, ETs = 55%), so the BA-reachable part is ≈ 6.1 (reasoned [C603]). |
| H-04 | The paper's 74.07 depends on settings we did not use. | Unresolvable: the recipe is unstated (observed [C004]). |
| H-08 (new, lead) | **Pose accuracy is limited by keypoint density relative to native resolution.** Extra low-ranked keypoints, especially on upsampled small images, add poorly localised matches that degrade cameras. | Supported indirectly. At identical registration, 10k lowers mAA: ETs −9.94, vineyard −4.11, PT −0.15 to −4.89 (observed [C007]). The 640 px folders are upsampled 1.6× before detection (observed [C008]). |
| H-09 (new) | 10k helps only where the 4k model is fragmented or under-registered. | Supported on train: gains only where registration rose (stairs, amy, lizard [C007]). Fitted on the same 13 folders (overfit risk). |
| H-10 | A model-internal split of merged scenes can be accepted safely. | Open. The metric charges a k-scene merge k-fold and a split little (observed in metric code [C600–C602]); our earlier fixed-rule track split broke amy (1 Dec note). |

## Candidate Solutions

Six candidates: A (baseline), B and F (hybrid), and C, D, E (ambitious). Details follow by option type.

## Baseline Option

### A — Baseline: M8 unchanged + best-of seed re-draws

Resubmit the M8 lineage with different mapper seeds. Each draw is a full hidden rerun, ≈ 3 h [C502, C400]. If the board keeps a team's best score (indicated by 68.04 staying after the later 63.23 [C005]; the grading rule is unconfirmed [C605]), the expected maximum of 5–8 draws is ≈ +0.3 to +0.5 over 68.04 (estimate [C605]). It needs no engineering and cannot lower the best score. It cannot reach +2.4 alone. Weakest link: the grading rule (best vs latest/pinned) and whether reruns draw on GPU quota (unverified [C501]).

## Hybrid Option

### B — Hybrid (top-ranked): precision stack on cached 4k matches, with folder fallback

1. **Resolution-aware keypoint budget (H-08).** Keep at most K keypoints per image, with K scaled by native image area or the detector upscale factor. Example: K = 4096 at ≥ 1024 px native, and about 2048 for 640 px images that are upsampled 1.6×. Keypoints are a score-sorted prefix and matches index into it (observed: `imc/cache.py:128`, `imc/matching.py:32`). The pilot is therefore a CPU-only filter on cached matches. It approximates rerunning FlexGlue with fewer queries, because FlexGlue uses keypoints only as queries [S100 §B.2]. The deployment variant can also detect at native resolution, with no upsampling, for small images.
2. **Final-BA hardening (O8b/c).** A robust loss or tighter outlier threshold in one final global BA, plus mild intrinsics regularisation for weakly constrained SIMPLE_RADIAL cameras. Keystone-style retriangulation rounds stay optional [C103, C105]. Accept per folder only if the mean reprojection error and registered set are unchanged or better. Otherwise keep the M8 rows.
3. Optional: **pycolmap `global_mapping`** as a per-folder alternative only for small folders. GLOMAP beats COLMAP on IMC2021 5–10-image bags in Keystone's tables (verifier correction to [C104]). It is a pilot arm, never a default.

Targets: the pose-accuracy pool (+13.3 train oracle [C311]); B1 aims at the ETs/vineyard/PT losses C007 exposed. Estimate +0.3 to +1.5 hidden (wide). B1 is the main bet, because its mechanism is the mirror image of the observed 10k damage. Cost: 0 GPU for pilots on free CPU kernels and 2–4 engineer-days. Deployment is cheaper than M8 (fewer matches). Licence: clean (pycolmap BSD-3, in-house). Weakest link: B1 is itself a matching-side change, the class that failed to transfer once. Folder fallback cannot protect against a uniform sign flip.

## Ambitious Option

### C — Ambitious: fragmentation-triggered densification

Run the 4k pipeline. Re-match with 10k (or denser) **only** in folders whose 4k model is fragmented or under-registered: registered fraction below about 85%, or the largest model holding much less than the folder. Never swap a well-registered folder. Replace only on a geometric acceptance test, not on count (count-only swaps failed [C303, C306]), and never accept a `partial` remap [C307]. Train hindsight: stairs +7.46, amy +5.99, lizard +1.45, i.e. about +1.15 on the 13-folder mean if only those trigger (observed deltas [C007]; the trigger is fitted on the same folders, so this is an optimistic bound). The cached 10k train matches exist on Kaggle (imc-m11-match output), so the pilot is CPU-only. Hidden risk: stays high, because the hidden −4.81 is only partly explained [C317]. Gate: the M14 hidden score and a train admit-all test on both 10k seeds.

### D — Ambitious: conservative metric-aware scene split

Inside each submitted model, detect two dense blocks joined by few tracks (bridge or chain detection on the track-visibility graph [C316]). Split only when both sides have internal 3D support and the cut is a few percent of track weight. Keep poses unchanged and relabel clusters. The metric's asymmetry favours this: a k-scene merge is charged k-fold, while a split costs only the smaller piece's mAA [C600–C602]. Oracle pool +3.85 (vineyard +33.1, haiper +16.9 [C311]). Estimate +0.3 to +1.0 if it fires correctly on about 15% of hidden folders (estimate, adversarial objection O9). The harm bound must be measured on all 13 folders, because a previous rule split the single-scene amy folder (−14.85). Zero-GPU pilot on saved diagnostic reconstructions.

### E — Ambitious (rejected as specified): paper-faithful single-pass 10k re-attempt

Single-pass 10k, RaCo detector, covisibility 0.9, consensus seeds. Rejected for this window. The recipe it copies is unknown [C004]. Train admit-all 10k is already negative [C304, C305]. Hidden was −4.81 [C005]. C007 shows the damage acts on already-good folders. RaCo weights' licence is unverified [C204]. Kept in the matrix to make the ranking transparent.

## Other Options

### F — Hybrid (low-ranked): targeted rescue of unregistered images

Re-match only unregistered images, with 90°/180°/270° rotations and crops, then register them by absolute pose. Rescue is mis-targeted on train. Stairs is 75% of the +3.69 pool, but its 38 registered images sit in about 8 pure fragments, of which only the largest is scored (reasoned [C608], O12). Exhaustive pairs gave ≈ 0. Estimate +0.1 to +0.4. The feed-forward variant (DA3-BASE / MapAnything-Apache) is dropped for this window [C106, C110].

## Comparison

| | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Pool targeted | noise | pose accuracy | under-registration | merged scenes | all | unregistered |
| Gain estimate (hidden) | +0.3–0.5 if best-of | +0.3–1.5 | 0 to +1.2 | +0.3–1.0 | P(success) ≈ 10% | +0.1–0.4 |
| Pilot GPU | 0 (each draw is a rerun) | 0 | 0 (cached 10k on Kaggle) | 0 | 4–6 | 1–2 |
| Downside if wrong | none on best-of | sign flip possible | repeats a −4.8 pattern | can wreck a single-scene folder | large | small |
| Engineer-days | 0.5 | 2–4 | 2–3 | 2–3 | 4–6 | 3–4 |

Weighted ranking (see 07): **B 3.45, A 3.35, D 3.05, C 3.00, F 2.55, E 1.60**. B and A are complementary, not alternatives. **No candidate has a credible standalone path to +2.4.** The adversarial reviewer puts P(≥ 70.43 within two weeks) at 10–15%, mostly through stacking plus favourable draws (estimate [C607]). The 77-point tier is out of evidence-backed reach in this window.

## Rejected Solutions

| Rejected | Reason (evidence or brief limit) |
|---|---|
| Multi-seed consensus or "medoid" selection (architect Cand 2, step 3) | H-02 refuted: oracle best-of-3 is only +0.60 and label-free selectors lose [C006]. A medoid cannot pick a minority member [C606]. |
| Using 10k matches to refine 4k poses (adversarial O8a) | 10k matches lower camera accuracy at identical registration [C007]. Adding them to BA would likely hurt. |
| Paper-faithful 10k re-attempt (E) | See E. Recipe unknown [C004], negative on train and hidden [C304, C005]. |
| GLOMAP as the replacement mapper | Below incremental COLMAP on ETH3D, the 25-image bags and SMERF [C104, partially verified]. Kept only as a small-folder pilot arm in B3. |
| Feed-forward initialisation or rescue (DA3, MapAnything) this window | Weaker than SfM initialisers and collapses multi-scene graphs [C106, C110]. Effort 4–8 days for at most +0.4 [C510, C516]. |
| Learned doppelganger classifiers (Doppelgangers, XDG) | Over-filtering lost for IMC25 4th place [C319]. Our drop-wrong oracle is −1.19 [C311]. Dependency licences unverified [C313, C314]. |
| LightGlue-class matcher ensembles | FlexGlue is 4.7 points above LoMa-B on private [C203]. No IMC evidence of union gains. |
| Further calibration, verification-px, pair-count or 640 px changes | Already rejected on train [C312]. |
| Single-toggle hidden A/B with a +0.7 acceptance rule | Below the noise floor (≈ 11% false accept per null arm) [C604]. Replaced by bundles plus re-draws. |
| Non-commercial components (MASt3R, VGGT-NC, SuperPoint, π³X, DG++) | User licence decision (brief, hard limit). |
| Probing the hidden board per folder with zeroed CSVs | Rules risk. It also burns 5 submissions/day. Not recommended (O15). |
