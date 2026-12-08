# Gap investigator report (RQ-06, RQ-07, RQ-09)

Run: imc-next-gains. Date: 2026-12-06. IDs: sources S300-S399, claims C300-C399.
Every number below is either read from a project file (cited) or labelled "estimate" with its basis.
"Not found" always means "not found in the searches listed under Coverage and Limitations".

## Headline (read this first)

1. **The train "+1.48" for 10k was never a good predictor of hidden.** Recomputed from our own arms table, the admit-all expectation of 10k vs M8 on train is about **-0.5** (estimate, C305), not +1.48. The +1.48 came from (i) the time guard skipping 4 PhotoTourism folders that lose with 10k (about +0.5 on the 13-folder mean), (ii) a lucky amy_gardens draw and a large stairs gain, and (iii) M8's own amy value being high. The train decision rule had already **rejected** 10k (guarded delta -0.33 vs threshold +0.77) [S303, C304]. The hidden re-test was run against that verdict.
2. **Residual is still large.** Against an expectation of about -0.5, the hidden result is -4.81, a residual of about -4.3 points that no file we can see explains. A pure mapper-seed explanation is not supported (base seeds span 0.61 points on the train mean [S303, C310]); a pure time-out explanation is not supported (a killed remap keeps the 4k rows [S306, C307]).
3. **Hidden logs are not visible to us** (Kaggle hides rerun output; the m11_run v2 files in build/m11/run_v2 are the *save run on train data*, [S301]). Everything about the hidden run is inference.
4. **Best remaining discriminator is the pending M14 score** plus an isolation pilot (section RQ-06, "Tests").

## RQ-06: why train +1.48 became hidden -4.81

### Evidence base

- m11_run v2 train run: 19,077 s (5.3 h); match 7,004 s, upgrade 1,426 s, map 10,306 s; deadlines cheap_end 26,100 s, map_end 28,200 s; 9 folders admitted, 4 PhotoTourism folders `skipped_time`; 8 of 13 replaced [S301, C300].
- Upgrade admission for the skipped folders was narrow: need 19,620-20,551 s vs left 19,430 s [S301, C301].
- Per-folder train scores of run_v2 vs M8 (audit scores): stairs 42.34 vs 23.53 (+18.81), amy 46.84 vs 36.85 (+9.99), lizard 90.01 vs 88.91 (+1.10), heritage 88.58 vs 89.46 (-0.88), ETs 57.53 vs 64.94 (-7.41), church 90.84 vs 91.89 (-1.05), haiper 68.56 vs 68.79 (-0.23), dioscuri 96.15 vs 96.28 (-0.13), vineyard (not replaced) 42.24 vs 43.32 (-1.08) [S302, S304, C302]. Sum +19.1 over 13 folders = +1.47, matching the reported +1.48.
- Arms table (4k seeds s0/s1/s2, 10k seeds k10up/k10s1; all 13 folders mapped, no time guard): 10k guarded mean delta -0.33, raw median -0.28, threshold +0.77, rule FAIL; mapper 7.28 vs about 2.0 s/image; max 14.08 s/image (amy) [S303, C304].

### Candidate causes, ranked by plausibility (with numbers)

| Rank | Cause | What the files show | Contribution to the -4.81 gap | Confidence |
|---|---|---|---|---|
| 1 | (e) Distribution shift plus few folders, on top of a negative-to-zero expected 10k effect | Train 10k per-folder deltas have sd about 4.1 (computed from the 13 guarded deltas in [S303]); 10k lowers the mean score of 7 of 13 folders on train (2 unchanged), wins mainly on stairs/amy/lizard. The hidden mean is over an unknown number N of folders. With N = 6, 9, 12 the standard error of a mean delta is about 1.7, 1.4, 1.2, so -4.3 below expectation is about 2.5-3.6 SE (Gaussian, crude; train has no single-folder 10k loss worse than -9.5 in 52 arm values) | Up to the whole residual, but only if hidden folders contain a failure mode not present in train (not testable from our files) | Low-medium. It is the residual explanation by elimination, not by direct evidence |
| 2 | Selection bias in the train number (not a cause of the hidden loss, but of the surprise) | Admit-all expectation vs M8 is -0.52 (computed from arms means minus M8 audit scores, see C305); run_v2 obtained +1.48. The four skipped PT folders alone are -0.53 in expectation | Explains about 2.0 of the 6.3-point gap between +1.48 and -4.81; leaves about -4.3 | High (arithmetic from [S302-S304]) |
| 3 | (b) Equal-count swaps | 4 of 8 replaced folders registered the same count (ETs 19=19, haiper 54=54, church 76=76, dioscuri 138=138); their train cost is -8.82 points, -0.68 on the 13-folder mean, dominated by ETs -7.41 [S301, S302]. Replacement rule is count-only (`min_registered_frac` 1.0, `min_registered_gain` 0) [S307, S310] | About -0.7 on train; on hidden perhaps -0.5 to -2 (estimate). Cannot explain -4.3 alone | Medium |
| 4 | Strict-gain swaps also lose (M14 premise is incomplete) | heritage registered 162 to 166 (strictly more) and still scored -0.88; its remap produced 10 models vs 9 [S301, S302] | Small on train; shows count gain is not evidence of quality | Medium |
| 5 | (c) Mapper seed variance, 10k-specific | At 4k, amy seeds give 30.72/33.76/30.54 (sd about 1.8) and base-seed train means span 0.61 (73.32/73.93/73.36). At 10k, amy gives 46.99/28.32 (gap 18.7) [S303]. So seed variance at 10k is several times larger on hard folders | A hard folder swinging by ±10-19 moves a 9-folder mean by 1-2 points; does not by itself reach -4.3 unless 2+ folders go bad | Low-medium |
| 6 | Partial remap accepted as replacement (code path) | runner.py rejects `killed`, `mapper_error`, `stage_error`, `invalid` only (line 508); a `partial` (cancelled, models kept) result with registered >= current passes `replace_folder` [S306, S307]. On train no remap hit its cap (largest 10k t_map 2,091 s of a 4,000 s deadline for amy [S301]); on hidden, bigger folders could (cap 20 s/image vs train max 14.1) | Only under time pressure or large folders; sign negative if triggered. Unquantifiable without hidden logs | Low (a code-level risk, not an observed failure) |
| 7 | (a) Time guard truncating work | See budget below. Truncation reverts a folder to 4k rows, so it wastes time but cannot by itself lose score, except through cause 6 | About 0 directly | Low |
| 8 | (d) Mapper-time / CPU contention slowing the *base* mapping of unswapped folders | Base cheap-pass `t_map` in run_v2 vs M8 kaggle_run: stpeters 1,030 vs 948 s (+9%), amy ">=1,096 (partial at cap)" vs 838 s (+31%); but vineyard 629 vs 723, sacre 739 vs 853, brandenburg 613 vs 712, piazza 655 vs 718, heritage 289 vs 334, church 85 vs 91, lizard 269 vs 308, dioscuri 214 vs 255 (faster) [S301, S305]. Unreplaced PT folders reproduce M8 scores exactly (sacre 90.42, stpeters 87.78, brandenburg 89.02) [S302, S304] | About 0 (identity of unreplaced folders on train) | Medium that contention is not a general problem; amy's slowdown is a single data point |

### Time-budget estimate for ~1,300 hidden images (estimate, not observed)

Basis: M8 hidden rerun took about 3 h (about 10.8k s) per docs/M8.md [S309, C308]; the M11 doc projects the same arithmetic [S308, C309]. Train M8 run total was 12,342 s for 1,945 images [S305]. For the M11 upgrade on hidden:

- Upgrade matching: about 27.5k kept pairs on train (8,819 admitted + 18,719 skipped, from [S301]) times 1,300/1,945 = about 18.4k pairs at 6.0-6.5 pairs/s = 2.8-3.1k s.
- Remaps: 7.3 s/image times 1,300 = about 9.5k s if serial.
- Total about 10.8k + 3.0k + 9.5k = about 23.3k s vs map_end 28,200 s and cheap_end 26,100 s: margin about 5k s (about 20%). If per-image 10k cost is 1.3x higher on larger hidden folders, about 26k s: at the edge.
- Admission uses 10 s/image estimates [S310], so on hidden almost all folders are likely admitted (the train skip of 4 folders was a train artefact of 1,945 images). Therefore the train +1.48 under-sold the number of folders that would be swapped on hidden (selection point above).
- Conclusion: time-outs are unlikely to dominate; they would revert folders to M8 (good) unless cause 6 applies. Confidence low-medium because hidden folder sizes are unknown (a few very large folders would break the 7.3 s/image linear assumption; train s/image rises with folder size, amy 14 s/image at 200 images).

### What can still be inferred without hidden logs

- The notebook produced a valid CSV on hidden (a score exists), so the final-write path ran; no inference about per-folder status is possible.
- M14 (strict swap) runs the same matching and remapping and only changes the acceptance rule. If M14 hidden is near 68, equal-count/strict-rule swaps explain the loss; if it stays at about 63-65, the cause is either swaps that gain registrations yet lose accuracy (heritage-type) or a side effect of running the upgrade at all (contention, partial path). This is the main discriminating readout already in the queue.

### Tests (cheap, distinguishing; stop rules)

1. **M14 hidden result** (already pending): >= 66 means equal-count swaps were the bulk of the damage; <= 65 means swap quality or side effects.
2. **Isolation pilot (needs approval; one submission, about 5 h GPU)**: upgrade enabled but replacement impossible (e.g. `min_registered_gain` huge). Score should equal M8's 68.04 within base noise; a deviation measures contention/side effects alone. Stop: if within ±0.5 of 68.04, drop contention.
3. **Train re-evaluation with admit-all** (CPU arms already exist, [S303]): any future upgrade variant should be judged on admit-all train values, not on a guard-filtered run.

## Hidden-robustness gap: properties a change must have to transfer

Derived from the evidence above (estimate/hypothesis, not proven):

1. Never trade a folder's existing rows for new rows on a count criterion alone (heritage lost -0.88 despite +4 registrations; equal-count ETs lost -7.41) [S302].
2. Never accept a `partial`/cancelled remap as a replacement [S306 line 508 gap].
3. Judge on the admission set hidden would see (admit-all), not on a time-guard-filtered run (selection bias of +2.0, C305).
4. Require a win on at least two mapper seeds per folder before swapping; 10k seed variance on hard folders is several times the 4k one (amy 18.7 vs about 3 points range) [S303].
5. No new work that shares CPU with the 4k path before the 4k path has finished (contention can push base folders into caps, e.g. amy).
6. Keep every change monotone at folder level: if a fallback to the M8 rows exists it should be the default on any doubt (M8 CSV rows are retained in `safe_csv`; [S307]).
7. Prefer changes whose train effect is not carried by one or two folders (10k's expected gain vs M8 is carried by stairs, about +8.3; the other 12 folders sum to about -15, i.e. about -1.2 per folder, computed from the arms means in [S303] minus M8 audit scores in [S304]).

## RQ-07: remaining audit failure classes

Audit (counterfactuals, not additive) on 13 train folders, base mean 73.74 [S304, C311]: GT poses +13.33 (amy +59.5, ETs +35.1, PT folders +9 to +12), oracle split +3.85 (vineyard +33.1, haiper +16.9), fill unregistered +3.69 (stairs +35.8, lizard +5.7, amy +4.6), drop wrong members -1.19.

| Class | Rejected / tried | Result (ours) | Status | Literature negative results |
|---|---|---|---|---|
| Pose accuracy (+13.3) | shared camera per image size: -16.1/-15.5, SIMPLE_PINHOLE -14.4/-2.45, 2 px verify +0.16/-0.27; 640 px descriptors -0.30 pure, +0.56 merged (amy-driven, 40% slower matching); exhaustive pairs about 0; 10k -0.33 train admit-all [S300, S303] | none helped on mean | **supported** gap: largest pool, still unaddressed after 5 experiments | IMC25 write-up (Japanese blog, second-hand): COLMAP parameter tuning found settings that helped some scenes but none that helped all, and gains did not carry to the leaderboard [S321, C318] |
| Oracle split / scene separation (+3.85) | graph/track scene splitting judged not generic (filenames leak the scene on train; hidden has none) [S300, S312] | not shipped | **supported** gap (generic split missing); the fix is the same as RQ-09 | Over-filtering pairs lowered the public score of the 4th-place IMC25 team [S321, C319]; our own "drop wrong" arm is -1.19 on train [S304] |
| Fill unregistered (+3.69) | 10k added registrations on stairs (35 to 44) and lizard/amy [S301] | stairs +18.8 in run_v2, but offset by losses elsewhere | **partially filled** (stairs only; not a general effect) | None found specific to this class in the searches |
| Drop wrong members (-1.19) | oracle only | negative | not a gap (filtering costs score) | same over-filtering result as above |

## RQ-09: permissive scene-disambiguation and clustering methods

### Candidate gaps

| ID | Gap | Status | Evidence | Confidence |
|---|---|---|---|---|
| G-01 | No generic (no filename leak) scene-split that is verified to help on train and hidden | **supported** (not found in searches) | Our splitting experiments not shipped [S300, S312]; audit oracle +3.85 [S304] | Medium |
| G-02 | Pairwise doppelganger classifier usable offline with permissive licence | **partially filled** | Doppelgangers (ICCV 2023) is an MIT-licensed repo (weights and LoFTR checkpoint terms not stated on the page) [S313, S314]; XDG repo (2026) Apache-2.0 including its checkpoint, built by fine-tuning Depth Anything 3 whose vendored licence text was not read [S316, S317]; MVDG builds on VGGT [S318]; Doppelgangers++ excluded by user decision [S315] | Medium; licences of base models unverified |
| G-03 | Track-based (classical) disambiguation | **partially filled** (prior art exists, applicability to a 4k-keypoint FlexGlue + COLMAP pipeline untested) | Wilson and Snavely, ICCV 2013, local clustering of tracks on the visibility graph, code on GitHub [S320]; limitation noted in a third-party summary: needs a dense enough visibility graph [S320] | Low-medium; not read in full |
| G-04 | Hierarchical/skeleton SfM that verifies community links with a two-view disambiguator | **partially filled** | HiSfM (Sept 2026), abstract only; code link given, repository URL guessed from abstract returned HTTP 404, licence not verified [S319] | Low |
| G-05 | Evidence that any of these helps on the IMC25 metric (cluster score and camera-centre mAA) | **supported** (not found) | The IMC25 top solutions we found used global retrieval, exhaustive matching with inlier filters, or a trained same-scene classifier; the classifier team over-filtered and lost on public [S321] | Medium-low (secondary sources) |
| G-06 | FlexGlue filter-threshold tuning as a cheap clustering lever | **not searched in literature**; internal evidence: covisibility gate 0.7 chosen on train (M6/M8) and drop-wrong oracle is negative [S304] | Low |

### Findings on RQ-09

- Pairwise classifiers cost O(n^2) pair evaluations; MVDG states this and argues for a single-pass multi-view model on VGGT (abstract only) [S318]. VGGT-1B weights are non-commercial per the brief, so MVDG-type routes need an explicit licence check before use.
- XDG is the only candidate found with both an Apache-2.0 repo and a checkpoint covered by that licence, but it depends on Depth Anything 3 weights (licence of the vendored model unread) and is trained for LaMAR-style pairwise accuracy; no IMC25 evidence [S316, S317].
- None of the found papers reports the IMC25 hidden-style metric. Transfer from their SfM benchmarks to a per-folder harmonic-mean score is unverified.
- Negative result (second-hand): IMC25 4th place trained a same-scene classifier (99% validation accuracy) and it removed too many pairs on the public set, lowering mAA; teams preferred loose recall-oriented settings [S321, C319]. The same blog says global DINOv2 retrieval struggled with look-alike scenes, while local-feature scoring (10th place) worked [S321, C320].

## Candidate Gaps (table)

| Gap | Status | Evidence | Searches run |
|---|---|---|---|
| G-RQ06a: train 10k gain predicts hidden | **refuted** (admit-all expectation -0.5; rule failed -0.33) | S302-S304 | file reads only |
| G-RQ06b: unexplained -4.3 hidden residual | **supported** (no visible cause) | S300-S306 | file reads; no hidden logs |
| G-RQ06c: replacement rule is count-only and accepts partial remaps | **supported** (code read) | S306, S307 | Grep runner.py, safe_csv.py |
| G-RQ07a: pose accuracy pool (+13.3) unaddressed | **supported** | S300, S303, S304 | file reads; web search (IMC25 write-ups) |
| G-RQ07b: generic scene split (+3.85) | **supported** | S304, S312 | file reads; arXiv, web |
| G-RQ07c: fill unregistered (+3.69) | **partially filled** by 10k on stairs | S301, S304 | file reads |
| G-01 to G-06 above | see RQ-09 table | | see log |

## Negative Results

- 10k keypoints: train admit-all -0.33 (rule FAIL); hidden 63.23 vs 68.04 (-4.81) [S303, S300].
- Shared camera per image size: -16.1, -15.5, -14.4 on train [S300].
- SIMPLE_PINHOLE per image: -2.45; 2 px verification: +0.16 / -0.27 (noise) [S300].
- 640 px descriptors: -0.30; merged640 +0.56 driven by amy; matching 40% slower [S300].
- Exhaustive pairs: about 0 (brief; project memory).
- Oracle "drop wrong members": -1.19 [S304].
- Equal-count 10k swaps: ETs -7.41, church -1.05, haiper -0.23, dioscuri -0.13 [S302].
- Strict gain swap, heritage: registered 162 to 166, score -0.88 [S301, S302].
- IMC25 4th place: classifier over-filtered pairs and lost on public [S321].
- IMC25 blog: no COLMAP parameter set helped all scenes; local gains did not transfer [S321].

## Novelty Search Log

| Tool | Query | Date | Hits screened |
|---|---|---|---|
| mcp__semantic-scholar__search_papers | "Doppelgangers: learning to disambiguate images of similar structures" (year 2023-) | 2026-12-06 | 0 (rate limited) |
| mcp__arxiv__search_papers | doppelganger disambiguation structure from motion symmetric repetitive structures (from 2023-01-01) | 2026-12-06 | 8 |
| mcp__arxiv__get_abstract | 2610.01098, 2608.29733, 2609.04718, 2512.03715 | 2026-12-06 | 4 |
| WebSearch | Image Matching Challenge 2025 Kaggle winning solution scene clustering look-alike writeup | 2026-12-06 | about 10 |
| WebSearch | Doppelgangers github sfm-disambiguation-colmap license | 2026-12-06 | about 15 |
| WebSearch | Image Matching Challenge 2025 discussion public private leaderboard shake-up scene clustering overfitting train vs test | 2026-12-06 | about 17 |
| WebSearch | Wilson Snavely "Network principles for SfM..." missing correspondences | 2026-12-06 | 10 |
| mcp__semantic-scholar__search_papers | disambiguating repeated structures SfM missing correspondences track conflicts | 2026-12-06 | 0 (response error) |
| WebFetch | github.com/ruojincai/doppelgangers (license) | 2026-12-06 | 1 page |
| WebFetch | github.com/xtcpete/xdg (license) | 2026-12-06 | 1 page |
| WebFetch | github.com/3dv-casia/HiSfM | 2026-12-06 | 404 |
| WebFetch | zenn.dev IMC2025 top solutions; smly-blog IMC2025 | 2026-12-06 | 2 pages |
| Project files | HANDOVER.md, docs/M8.md, M10.md, M11.md, configs/default.yaml, imc/upgrade.py, runner.py, safe_csv.py, build/m11/{table.md, run_v2/*}, build/m8/kaggle_run/run_report.json, build/m10/audit_run/m10_out/audit.md, weak_folders.md, build/m14/quick/run_report.json | 2026-12-06 | all read or grepped |

## Open Questions

- What are the hidden folder count and sizes? (Determines both the time-guard behaviour and the standard error of any hidden delta.)
- Did any hidden remap hit its cap and get accepted as `partial`? (Not visible; fix the acceptance rule regardless.)
- M14 hidden score (pending, ref 59410170) and the isolation pilot decide between "swap quality" and "side effects".
- Licences to verify before any RQ-09 route: Doppelgangers weights and its LoFTR checkpoint; Depth Anything 3 variant used by XDG; VGGT variant used by MVDG; HiSfM repository (URL unverified).
- Whether M8's amy value (36.85) is itself a high draw (4k base seeds give 30.5-33.8): affects how much of the stairs/amy gain is real.

## Coverage and Limitations

- Databases: arXiv search (one query, 8 results), arXiv abstracts (4), web search (4 queries), GitHub pages (3), two blog pages. Semantic Scholar was rate-limited or returned an error on both calls, so citation-graph and forward-citation checks of Doppelgangers and the classical track-based papers were **not done**.
- Not covered: Kaggle discussion threads (not retrievable; second-hand via a Japanese blog and slide-deck snippets), full text of Doppelgangers, Doppelgangers++, MVDG, XDG, HiSfM (abstracts only), non-English literature beyond the Japanese blog, workshop papers, code search beyond three repos, preprints newer than the retrieval date.
- Licence statements come from repository landing pages; LICENSE files and weight cards were not opened. HiSfM repo URL returned 404.
- Hidden-run behaviour is inferred, never observed. Time-budget numbers are estimates from train timings and the M8 hidden run duration quoted in docs/M8.md.
- "Not found" statements describe only the searches above; they do not show that no prior work exists.
- Statistics (sd about 4.1, standard errors) use 13 train folders and Gaussian assumptions; train folders are not the hidden folders.
