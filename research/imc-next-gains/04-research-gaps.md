# Research Gaps

Development orientation: "gaps" here are practical gaps between our pipeline and a higher hidden score, tested against prior systems. Academic novelty is not an objective (brief). Full worker narrative: `work/gap-investigator.md`.

## Identified Gaps

| ID | Gap | Status | Pool at stake (train audit, not additive) |
|---|---|---|---|
| G-A | **Validation gap: train does not predict hidden.** Our only train→hidden pair with a real change flipped sign (10k: +1.48 train → −4.81 hidden). Every future decision inherits this. | supported | all |
| G-B | **Unexplained 10k hidden loss** (≈ −4.3 after the selection-bias correction). | supported, unresolved | — |
| G-C | **Folder replacement rule is count-only and can accept partial remaps.** | supported (code read) | any multi-hypothesis design |
| G-D | **Registered-pose accuracy unaddressed** after five rejected experiments. | supported | +13.33 |
| G-E | **No generic scene split** (no filename leak) that is safe on single-scene folders. | supported | +3.85 |
| G-F | **Unregistered views** filled only incidentally (10k on stairs). | partially filled | +3.69 |
| G-G | **Recipe of the 77-point entries / paper 10k unknown.** | supported (not found) | ≈ +9 |
| G-H | **Permissive doppelganger classifier with IMC evidence.** | not found | part of +3.85 |

## Evidence for Each Gap

- **G-A.** Train run_v2 +1.48 [C302] vs hidden 63.23 [C005]. The train number was selection-biased: the time guard skipped four PhotoTourism folders that lose with 10k, and amy/stairs drew high; the admit-all expectation is ≈ −0.5 (estimate [C305]) and the guarded arms rule had already failed (−0.33 vs +0.77 needed [C304]). Lead observation: the ongoing board is a single combined split [brief assumption] and is the grading metric itself, so hidden-board feedback is not "overfitting to public" in the usual sense — but one hidden run is a single noisy sample over an unknown, probably small number of folders (SE of a mean delta ≈ 1.2–1.7 for 6–12 folders, estimate [C317]).
- **G-B.** Ruled out or too small: upstream FlexGlue bug (pin = head [C001]); time-outs (estimated hidden budget ≈ 23.3k s vs 28.2k map_end [C309]; a killed remap keeps 4k rows [C307]); CPU contention (base folders mapped as fast or faster and unreplaced folders reproduced M8 exactly [C321]); 4k seed noise (range 0.61 [C310]). Plausible but unquantified: equal-count swaps (−0.68 on train [C303]), count-gain swaps that still lose (heritage [C306]), 10k-specific seed variance on hard folders (amy 46.99 vs 28.32 [C310]), and a hidden-only failure mode (hypothesis by elimination [C317]). The paper's own 10k recipe is unstated [C004].
- **G-C.** `runner.remap_one` rejects only killed / mapper_error / stage_error / invalid; `safe_csv.replace_folder` then checks registered count only (observed [C307]). Any candidate that chooses between reconstructions needs a better selector.
- **G-D.** Audit: GT poses for registered images +13.33 (amy +59.5, ETs +35.1, PT +9–12) [C311]; untouched by calibration, verification, 640 px, exhaustive pairs or 10k [C312]. Literature offers refinement (Keystone-style re-triangulation + global BA [C103, C105]) with small published internet-photo gains, and all primitives are in our wheel [C003].
- **G-E.** Oracle split +3.85 (vineyard +33.1, haiper +16.9) [C311]; our fixed-rule track split broke amy (1 Dec note); over-filtering is a repeated negative result (our drop-wrong −1.19 [C311]; IMC25 4th place [C319]).
- **G-F.** Stairs registered 35→44 at 10k [C302] but not generally. No literature tests feed-forward rescue on IMC-style folders [C106, C110].
- **G-G.** No public notebook since June [C002]; Kaggle pages unreadable [C214]; FlexGlue repo has no IMC script [C202].
- **G-H.** Doppelgangers (MIT code, weights unclear [C313]), XDG (Apache-2.0, vendors DA3 [C314]), MVDG (VGGT-based [C315]), track-based prior art [C316]: none with IMC25 evidence.

## Novelty Search Limitations

Searches: arXiv (doppelganger/disambiguation, global SfM, feed-forward hybrids, IMC2025 solutions), web (IMC2025 write-ups, licence pages), GitHub landing pages, project files. Semantic Scholar was rate-limited on every call (5 failures across workers), so no forward-citation or recommendation search was done. Kaggle discussions, write-ups and the 77-point teams' material were inaccessible [C214]. Licence statements come from landing pages, not LICENSE files. "Not found" means not found in these searches only; novelty is not claimed.

## Negative Results

Ours (train unless stated): 10k admit-all −0.33 and hidden −4.81 [C304, C005]; shared camera per image size −14 to −16, SIMPLE_PINHOLE −2.45, 2 px verify ≈ 0, 640 px −0.30, exhaustive pairs ≈ 0 [C312]; oracle drop-wrong −1.19 [C311]; equal-count swaps (ETs −7.41) [C303]; strict-gain swap still lost (heritage −0.88) [C306]; fixed-rule track split broke amy (1 Dec note). Literature: GLOMAP below incremental COLMAP on ETH3D and sparse IMC2021 bags [C104]; feed-forward models collapse multi-scene graphs [C110] and do not beat COLMAP as initialisers [C106]; Keystone's internet-photo gains are small [C103]; no COLMAP parameter set helped all IMC25 scenes and a same-scene classifier over-filtered (second-hand [C318, C319]); LoMa 10k times out on Kaggle [C205].
