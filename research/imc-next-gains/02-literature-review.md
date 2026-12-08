# Literature Review

## Summary

One published configuration (FlexGlue at 10k keypoints) shows a large gain on this exact board, but its recipe is unstated and our 10k attempt lost 4.81 [C100, C004, C005]. Refinement of registered cameras is the best-supported literature lever for the largest audit pool, with small published internet-photo gains [C103]. Global SfM and feed-forward 3D models are not better back-ends for these folders [C104, C106, C110]. Scope follows.

Papers and reports bearing on three questions: what produced the published 74.07 FlexGlue result on this exact leaderboard (RQ-02); which SfM back-ends or refinement stages improve camera accuracy over incremental COLMAP (RQ-03); and whether permissively licensed feed-forward 3D models can initialise, rescue or refine IMC reconstructions (RQ-04). Window: 2023–2026, emphasis Oct 2025–Dec 2026. Workers: literature-researcher (S100–S107), lead (S004→S100 alias, S001–S005), gap-investigator literature passes (S313–S320). Full worker narrative: `work/literature-researcher.md`.

## Key Papers

| Source | What it gives us | Status |
|---|---|---|
| FlexGlue (Lindenberger et al., arXiv 2610.32976) [S100] | Only published result on the IMC25-ongoing hidden board with a permissive-code matcher: 61.23 (no filter) → 65.65 (covisibility filter, 4,096 DaD keypoints) → **74.07 at 10k keypoints** (reported [C100]). Detector ablation at 4k: SuperPoint 66.6, DaD 65.7, RaCo 66.6 (reported [C102]). | Read in full text by lead and literature-researcher |
| Keystone (arXiv 2611.39121) [S101, S107] | Training-free iterative re-triangulation + BA, then global soft-L1 BA, applied to any initial cameras. ETH3D COLMAP AUC@1 54.3 → 72.8; IMC2021 internet-photo bags only +1.1 to +2.3 AUC@3, shrinking with bag size (reported [C103]). Track completion/merging/filtering is the main ingredient (reported [C105]). | Keyword-passage read; no code announced |
| GLUEMAP (Pan, Schönberger, Pollefeys; arXiv 2605.26103) [S102] | Global motion averaging + feed-forward priors + augmented BA; SIFT+GLOMAP best on full IMC2021 sets; published pipeline depends on Doppelgangers++ (non-commercial) (reported [C107]). Feed-forward models collapse multi-room/symmetric graphs without disambiguation (reported [C110]). | Keyword-passage read |
| Depth Anything 3 (arXiv 2511.10647) [S106] + model cards [S103, S104, S105] | DA3-BASE (0.12B) and MapAnything-Apache (~1B) are Apache-2.0; VGGT-1B-Commercial is under a gated custom AUP licence (observed [C108]). DA3's "+44.3% over VGGT" pose claim is abstract-only on its own benchmark (reported, partially verified [C109]). | Abstract + model cards |
| IMC2025 top-team roundups (secondary) [S208] | Pair selection decided rankings; all top teams used COLMAP; crops/multi-resolution and 90° rotation retries were common; 4th place's same-scene classifier over-filtered on public (reported, unverified [C208, C318, C319]). | Second-hand summaries only |

## Thematic Analysis

**1. Keypoint budget is the only published large lever on this board, and we cannot reproduce it.** The paper's 4k→10k step is +8.42 on the ongoing board (reported [C100]). Our 4k is already 2.39 above the paper's 4k (68.04 vs 65.65; same board, different pipelines, so only loosely comparable [C005, C100]), but our 10k upgrade scored 63.23 (observed [C005]). The paper states neither detector, matching mode, pair selection, covisibility threshold nor mapper for the 10k row, only "without extensive tuning" (observed [C004, C101]). The ETH3D experiments use hloc/COLMAP defaults, exhaustive pairs and covisibility 0.9 (reported [C101]); applying those to IMC is an assumption. So the paper is evidence that *some* 10k configuration gains a lot on hidden, not that ours will.

**2. Refinement of already-registered cameras is the best-supported way to attack the largest audit pool (+13.3, [C311]) — but published gains on internet photos are small.** Keystone's large ETH3D gains shrink to +1–2 AUC on IMC2021 bags [C103]; it reports relative-pose AUC, not camera-centre mAA, so the numbers are **not directly comparable** to the Kaggle score. Its active ingredient (track completion, merging, filtering + re-triangulation [C105]) can be approximated with pycolmap 4.2.1 primitives we already ship (observed [C003]).

**3. Global SfM is not a better back-end here.** GLOMAP trails incremental COLMAP on ETH3D (5 cm recall 75.1 vs 89.0) and on sparse IMC2021 bags in Keystone's comparison (reported [C104]); GLUEMAP ranks SIFT+GLOMAP best only on full IMC2021 sets with a different matcher [C107]. The IMC2025 winner's negative GLOMAP result (project docs, not re-verified) agrees. A global mapper is at most a second hypothesis per folder, not a replacement.

**4. Feed-forward 3D models are weaker initialisers and fragile on mixed folders.** After refinement, seven feed-forward initialisers (including DA3 and MapAnything) end close to — not above — COLMAP (reported [C106]); they collapse multi-scene graphs unless pairs are disambiguated first (reported [C110]). The only untested role is rescuing images COLMAP leaves unregistered (+3.69 audit pool [C311]); no source tests that on IMC-style folders.

**5. Scene disambiguation beyond FlexGlue's own filter has weak permissive options.** FlexGlue's paper clusters by the retained-pair graph alone [C111]. Doppelgangers (MIT code, weight licences unstated [C313]), XDG (Apache-2.0, vendors DA3 [C314]) and MVDG (VGGT-based [C315]) have no IMC25 evidence. Track-graph disambiguation (Wilson & Snavely 2013) is prior art [C316]; our own fixed-rule track split broke amy (−14.85) in the 1 Dec note.

## Benchmarks and Datasets

- **IMC25-ongoing hidden board** (Kaggle score: per-folder harmonic mean of camera-centre mAA and clustering, mean over folders). The only setting where FlexGlue's numbers and ours are on the same metric [C100, C005]. Hidden folder count and sizes are unknown.
- **ETH3D SfM, IMC2021 bags** (relative-pose AUC / Sim(3) recall) for Keystone, GLOMAP, GLUEMAP: **not directly comparable** to the Kaggle score [C103, C104, C107].
- **Our 13 train folders** (offline official scorer): the only per-folder diagnostics we have; their transfer to hidden is unreliable (10k: +1.48 train, −4.81 hidden; [C302, C005]).

## Contradictions and Open Questions

- **10k sign flip.** Paper: +8.42 hidden [C100]. Ours: −4.81 hidden, +1.48 train (selection-biased; admit-all train expectation ≈ −0.5, estimate [C305]). About −4.3 is unexplained by visible causes (hypothesis [C317]). Upstream FlexGlue bug fixes are ruled out: our pin is the upstream head (observed [C001]).
- **Global vs incremental.** Keystone finds GLOMAP below COLMAP [C104]; GLUEMAP finds SIFT+GLOMAP best on full IMC2021 [C107]. Different matchers and data; unresolved for IMC25.
- **Refinement magnitude.** Keystone's big ETH3D gain vs small IMC2021 gain [C103]: which regime our hidden folders resemble is unknown.

## Coverage and Limitations

Searched: arXiv (FlexGlue full text; keyword searches for global SfM, feed-forward hybrids, IMC2025 solutions, DA3), Hugging Face model cards, Keystone project page, Semantic Scholar (rate-limited: 3 + 2 failed calls, no results). Not covered: InstantSfM, pixel-perfect/featuremetric SfM, Glob3R, DGSfM, HETA++, InitFree-SfM, view-graph pruning (titles only); MapAnything/DA3 per-dataset pose tables; full VGGT-Commercial licence text; any write-up by the 77-point teams (none found; Kaggle discussion pages were unreadable to web tools [C214]). Keystone and GLUEMAP were read via keyword passages. English only, through 2026-12-06.
