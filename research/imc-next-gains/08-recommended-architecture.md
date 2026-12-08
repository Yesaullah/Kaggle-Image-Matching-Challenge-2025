# Recommended Architecture

## Recommendation

**Keep M8 as the backbone. Run a zero-GPU pilot programme on cached matches. Ship winners as one bundled submission, and use best-of seed re-draws as the submission policy.**

1. **Engineering track: candidate B, the precision stack.** The main bet is **B1, a resolution-aware keypoint budget**: fewer, better-localised keypoints on small or upsampled images, and optionally native-resolution detection. The mechanism comes from our own data. At identical registration, adding keypoints *lowered* pose accuracy, most on the 640 px folders that our detector upsamples 1.6× (observed [C007, C008]). The second part, **B2**, hardens the final BA with a robust loss, a tighter outlier threshold and mild intrinsics regularisation, accepted per folder with M8 fallback. **B3** is an optional global-mapper arm for small folders only. All three pilot on free CPU kernels.
2. **Parallel zero-GPU pilots:** **D**, a conservative split of merged models with a harm bound on all 13 folders, and **C**, 10k only for fragmented or under-registered folders, using the cached 10k train matches.
3. **Submission policy: candidate A.** While pilots run, use spare daily submissions for M8-lineage seed re-draws, *if* the grade uses the team's best score. This step is conditional and must be confirmed first.
4. **Do not spend GPU on the paper-style 10k re-attempt (E)** or on feed-forward rescue in this window.

**Alignment with the brief.** The goal is the hidden Kaggle score within 1–2 weeks (priority 1), and every element is ranked by expected hidden gain and downside safety. Cost did not decide anything: B, C and D pilot at zero GPU because they reuse cached matches, not because of a CPU-only constraint. The ~30 GPU-h/week is kept for confirming re-matches and hidden submissions. Novelty (secondary) is served by B1 and D: a resolution-aware keypoint budget and a metric-aware split are identifiable own components for the CVPR-style report. The ambition is "substantial", and the honest result is that **no evidence-backed path reaches +2.4 alone**. P(≥ 70.43 within two weeks) is ≈ 10–15% (estimate [C607]). The 77-point tier is out of reach on current evidence (G-G).

## Confidence

**Low to moderate.**
- The ranking: moderate. B vs A is a close call (margin 0.10), but they are complementary.
- B1 producing a real hidden gain: low. The evidence is indirect, a mirror image of the 10k damage, and nobody has measured the direction itself.
- The negative conclusions: high. Medoid seed selection, 10k-as-refiner, the paper-10k re-attempt and feed-forward rescue are all rejected on measured or verified evidence [C006, C007, C004, C304, C106, C110].

## Architecture Overview

```
                 (unchanged M8 path, GPU)                       (new, CPU, inside the same notebook)
images ─► DaD detect ─► FlexGlue-GeM retrieval ─► FlexGlue match ─► [B1] per-image keypoint budget K(native size)
                                                                     │  (filter matches to the K-prefix; pilot)
                                                                     ▼
                                              geometric verification (4 px) ─► pycolmap incremental mapper
                                                                     │
                     ┌───────────────────────────────────────────────┤ per folder
                     ▼                                               ▼
              [B2] final-BA hardening                       [D] conservative split test
              (robust loss, outlier filter,                 (two dense blocks + few bridging
               intrinsics regularisation)                    tracks ⇒ relabel, poses unchanged)
                     │                                               │
                     └──────────► folder-level acceptance gate ◄─────┘
                                  (registered set unchanged; reprojection error not worse;
                                   on any failure or exception ⇒ M8 rows for that folder)
                                                     │
                                                     ▼
                                       safe_csv ─► submission.csv
[C] optional: folders whose 4k model is fragmented/under-registered ⇒ 10k re-match + remap,
    replacement only via geometric acceptance (never count-only, never 'partial')
```

## Components

| Component | What it does | Evidence | Status |
|---|---|---|---|
| M8 backbone | DaD 4k @1024, FlexGlue-GeM, FlexGlue 512, covis 0.7, incremental multi-model, SIMPLE_RADIAL per image | 68.04 hidden [C005] | exists |
| B1 keypoint budget | K = f(native long side or upscale factor). Pilot: filter cached matches to keypoint index < K. Deployment: same filter, or native-resolution detection for small images | [C007, C008]; prefix storage `imc/cache.py:128` | pilot needed (EXP-001) |
| B2 BA hardening | Extra global BA with a robust loss and outlier filtering, mild focal/k1 priors; `pycolmap.bundle_adjustment`, `triangulate_points` | [C003, C103, C105] | pilot needed (EXP-002) |
| B3 global mapper (optional) | `pycolmap.global_mapping` for folders ≤ ~30 images, compared against incremental | [C003]; small-bag wins (verifier note on C104) | pilot arm in EXP-002 |
| D split | Track-visibility graph per model; accept a split only with internal support on both sides and a weak bridge | [C600–C602, C311, C316] | pilot needed (EXP-003) |
| C triggered 10k | Fragmentation/under-registration trigger, geometric acceptance | [C007, C307] | pilot needed (EXP-004) |
| Acceptance gate | Folder-level monotone fallback to the M8 rows | gap-investigator robustness rules [C317 notes], [C307] | design |
| Submission policy A | Seed re-draws on a best-of board | [C604, C605] | needs the grading rule confirmed |

## Data Flow

1. The GPU stage is unchanged from M8: extraction, retrieval and matching write the cached stores (`build/cache` / `/tmp/imc_cache`).
2. B1 filters each pair's match indices to the per-image prefix K before database import. It costs nothing on GPU and slightly reduces verification and mapper time.
3. The mapper produces models. B2 and D then run per folder on CPU after the 4k path for that folder finishes, with no CPU contention with the base path (gap-investigator rule 5).
4. The acceptance gate compares each new result with the M8 result for the folder and writes either the new rows or the M8 rows.
5. Time budget: the M8 hidden rerun takes ≈ 3 h [C502]. B2 adds ≈ 0.1–0.5 s/image (estimate [C512]) and D is graph work in seconds. The 9 h limit is not at risk.

## Alternatives Considered

- **A alone** (seed re-draws only): safe but capped at ≈ +0.3 to +0.5 [C605]. It is folded in as the submission policy.
- **C, 10k only where fragmented:** the only route with a measured large per-folder gain (stairs +7.46 [C007]), but transfer risk is high after −4.81 on hidden. It stays a CPU pilot.
- **D, conservative split:** the second-largest pool (+3.85). It runs as a pilot with a strict harm bound.
- **E, paper 10k re-attempt:** rejected for this window ([C004, C304, C005]).
- **F, rescue; feed-forward rescue; GLOMAP replacement; medoid seeds; 10k-as-refiner; learned doppelganger classifiers; LightGlue ensembles:** rejected or deprioritised (05 › Rejected Solutions).

## Assumptions

- (assumption) The grading takes the team's best leaderboard score. The board kept 68.04 after a lower later submission [C605], but the course rubric is unconfirmed.
- (assumption) The local `tools/imc25_utils/metric.py` matches the Kaggle scorer: it has matched the hidden ranking direction once, and that is all.
- (assumption) The cached 4k and 10k train matches and the saved diagnostic reconstructions are still available on Kaggle (imc-m5-match, imc-m11-match, imc-m8-diag outputs) for CPU pilots.
- (assumption) Filtering cached matches to a keypoint prefix approximates re-matching with fewer keypoints. A positive pilot is confirmed with one real re-match before submission.
- (hypothesis H-08) Keypoint density relative to native resolution limits pose accuracy on small images.
- (assumption) Hidden folders resemble train enough that a no-regression result on all 13 train folders is necessary, but not sufficient, for shipping.
