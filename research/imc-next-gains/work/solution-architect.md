# Solution architect: candidate designs (RQ-10)

Date 2026-12-06. IDs: new claims C400-C409 (see solution-architect-evidence.json). All gains below are **estimates** (labelled E, with basis); none is a prediction of fact. "Train" = our 13 offline folders; "hidden" = Kaggle ongoing board.

## Framing facts that shape every design

1. **A hidden evaluation is a full notebook rerun, not a <1 h job.** HANDOVER (2026-12-05, M14 quick-save): the quick-save variant maps only the smallest folder in the *save* run so a submittable file exists fast; the *competition rerun* maps everything [C400]. M8's hidden rerun took about 3 h [C308 via gap-investigator]. So each hidden A/B arm costs roughly 3-6 GPU-h of quota (charge for reruns unverified, assumption C406). With ~30 GPU-h/week for experiments and two accounts, a realistic hidden-A/B budget is **about 6-10 arms in two weeks** (E), not 5/day.
2. **Train is a weak filter, hidden is noisy.** Train mean moves 0.61 across mapper seeds [C310]; 10k expectation on train was about -0.5, not +1.48 [C305]; residual about -4.3 on hidden unexplained [C306-C309]. Hidden run-to-run noise is unmeasured (hypothesis H-01).
3. **Everything that wins must be monotone at folder level** (fallback to M8 rows by default), per gap-investigator robustness properties (C317).
4. Biggest pool is pose accuracy (+13.3 oracle), but five direct attacks (shared camera, pinhole, 2 px verify, 640 px, exhaustive) all failed on train [C300]. What remains untried on that pool are *post-hoc* optimisation of the existing models (retriangulation + BA, multi-hypothesis consensus) and the 10k route.

## Hypotheses

| ID | Hypothesis | Underlies | Test |
|---|---|---|---|
| H-01 | Hidden run-to-run noise of the unchanged M8 notebook is small (sd <= ~0.5) so that +1 differences are detectable with N arms of 1 run | Cand 1 | Re-run M8 with a different mapper seed; compare to 68.04 |
| H-02 | Mapper-seed variance per folder is large enough that a consensus (medoid) over K incremental reconstructions has higher expected score than one reconstruction, without needing GT | Cand 2 | Free: compute from existing CPU arms (4k seeds s0/s1/s2, 10k arms) in S303: best-of / medoid-of-seeds vs mean-of-seeds, using the audit scorer |
| H-03 | Registered models contain bundle-adjustment-fixable pose error (partial tracks, short-track outliers) that retriangulation + global BA reduces; gain exists for IMC-style internet photos beyond the +1-2 AUC seen on IMC2021 | Cand 2 | CPU pilot on saved train models (amy, ETs, PT folders): mAA before/after |
| H-04 | The paper's 74.07 (10k) depends on settings we did not use (detector RaCo/SuperPoint, covisibility 0.9, pair selection, mapper budget) [C100, C101, C102]; with those, 10k is positive on our train admit-all | Cand 3 | GPU pilot on 5 swing folders; train admit-all (C305 rule) |
| H-05 | Some unregistered images fail because of pair selection/rotation/scale (not content), so crops, 90 degree retries or higher-resolution re-matching registers them (3rd place IMC2025 trick) [C208] | Cand 4 | List unregistered images on train; re-match only those against registered neighbours |
| H-06 | A permissive feed-forward model can place rescue images roughly right when aligned to COLMAP neighbours via Sim(3) | Cand 4b | Only after H-05 shows content-limited failures remain |
| H-07 | Equal-count / partial swaps and selection bias, not 10k per se, explain most of the hidden loss | gate for Cand 3 | M14 hidden score (pending, ref 59410170): >= 66 supports; <= 65 refutes |

## Candidates

### Candidate 1 (BASELINE): Hidden-board A/B programme of cheap toggles on M8

**Mechanism.** Treat the ongoing board as the validator, as it is the final metric (single combined split, assumption in brief). Run a small, ordered set of single-toggle arms off the M8 notebook, each a full hidden rerun: (0) M8 with a different mapper seed (noise calibration and seed harvest), (1) covisibility 0.9 instead of 0.7 (paper's setting on ETH3D [C101]; upstream FlexGlue fixes #16/#18 if our snapshot predates them [C201]), (2) RaCo detector at 4k (paper: 66.6 vs DaD 65.7, licence of weights unverified [C102, C204]), (3) one mapper-option change (e.g. min_num_matches, init triangulation angle) — IMC25 writeups say tuning helped some scenes, none all [C318], so lowest priority.
**Targets.** Generic; nothing in the audit specifically. Some touch scene splitting (covis) and unregistered.
**Expected gain (E).** +0.3 to +1.5 hidden if any toggle sticks; P(reach +2.4 alone) about 5-10%. Basis: detector spread <= 0.9 at 4k [C102]; train seed span 0.61 [C310]; covis effect unmeasured. Treat as estimate, wide uncertainty.
**Key assumptions.** H-01 (noise small); rerun quota is chargeable but affordable (C406); toggles are roughly additive (not guaranteed).
**Failure modes.** Noise larger than signal, leading to chasing noise; spending 4-6 arms for nothing; covis 0.9 is a train-rejected-direction risk (M6/M8 chose 0.7 on train; but train transfer is weak).
**Evidence that falsifies.** Arm 0 (pure seed change) differs from 68.04 by more than 1 point: then no single-run A/B below ~2 points is interpretable; stop programme and use only large effects.
**Cheapest pilot / stop rule.** Arm 0 first. If |delta| <= 0.5, proceed to arm 1; accept a toggle only when hidden delta >= +0.7 (about 1.5x noise) and train delta is not significantly negative. Stop after 4 arms without a +0.7.
**Cost (E).** 4 arms x 3-5 GPU-h = 12-20 GPU-h; 1 engineer-day (configs exist). 
**Licence.** FlexGlue/DaD as status quo; RaCo weights licence not verified (do not ship until checked).
**Weakest link.** Hidden noise unmeasured and the quota charge of reruns unverified.
**Course value.** None for "novel model".

Design note on risk of A/B-on-hidden: if the course grade uses the best/last submission on this board, selecting on hidden is valid for grading but a winner's-curse applies to any claim of "true" gain; keep the final submission a *rerun-stable* one (do not pick a lucky seed whose score depends on nondeterministic mapper order unless re-run confirms).

### Candidate 2 (HYBRID): Monotone CPU post-processing stack: multi-hypothesis consensus + retriangulation/BA, with M8 fallback

**Architecture / data flow.** M8 pipeline unchanged through matching (GPU, same cost). Mapper stage (CPU, in the same notebook while GPU would otherwise idle; careful: M11 gap-investigator property 5 warns about CPU contention with the base path, so run after the base 4k pass finishes):
1. K = 3-5 incremental reconstructions per folder with different seeds (CPU; 4k mapper ~2.0 s/image per seed [C303 sources], so about +4-8 s/image total, E).
2. Optional extra hypothesis: pycolmap global_mapping (GLOMAP) as one member of the pool, never as the replacement (GLOMAP below incremental on ETH3D/IMC2021 [C104]; API exists in pycolmap 4.2.1 [C003]).
3. Select per folder by consensus: medoid hypothesis (smallest median Sim(3)-aligned camera-centre disagreement to the others over co-registered images; ties broken by registered count). No GT needed. Reject a hypothesis that registers fewer images than the M8 default by a margin (count is a veto, not a selector, because count-only selection failed [C302]).
4. Keystone-style refinement of the selected model: iterative retriangulation (IncrementalTriangulator) + global BA, a few rounds, accept only if proxy checks hold (mean reproj error not worse, no more than X% of poses move more than a threshold, registered count unchanged) [C103, C105].
5. Folder-level fallback to the M8 rows on any exception or failed proxy.
**Targets.** Pose accuracy pool (+13.3 oracle) and seed-variance (amy +-1.8, 10k +-10 [C310]); mild effect on fill-unregistered (retriangulation can register no new images but BA can fix wrong ones).
**Expected gain (E).** Consensus selection: +0.2 to +0.8 (basis: train mean seed span 0.61, per-folder sd about 1-2; reduction not elimination). Retriangulation + BA: +0.2 to +1.2 (basis: Keystone IMC2021 gains +1.1 to +2.3 AUC@3 shrinking with bag size [C103]; ETH3D large gains do not transfer; metric differs). Combined +0.4 to +1.8; P(>= +2.4) about 5%. Not additive with other candidates by construction (same pool).
**Key assumptions.** H-02, H-03; medoid agreement correlates with accuracy (hypothesis); Keystone-like refinement works with SIMPLE_RADIAL per-image intrinsics (BA may refine intrinsics; shared-camera BA was catastrophic [C300], so keep per-image).
**Failure modes.** Doppelganger-contaminated models are self-consistent across seeds (medoid selects a consistently wrong merge); retriangulation shifts well-registered cameras (mAA drops); time budget (K seeds on large folders; amy 14 s/image at 10k, much less at 4k); wrong BA convergence on weak folders.
**Falsifying evidence.** Step-1 free analysis on S303 arms shows oracle best-of-3 gain <+0.8 train AND medoid ≈ mean: then H-02 is dead; or CPU pilot of step 4 gives < +1 train point on swing folders (literature researcher's stop rule [open question in literature-researcher.md]).
**Cheapest pilot / stop rule.** Pilot A (0 GPU, hours): from existing 4k seed arms compute medoid-vs-mean-vs-oracle per folder. Pilot B (CPU Kaggle kernel, 0 GPU quota; one-two engineer-days): refinement on saved train models of amy, ETs, 2 PT folders. Stop: Pilot A oracle gap < 0.8 -> drop step 3; Pilot B < +0.5 train mean on those folders or any folder < -2 -> drop step 4. Ship only if admit-all train (not guard-filtered) is >= +0.5 and no folder < -1.5.
**Cost (E).** GPU: 0 extra for pilots; hidden arm 1 rerun (about 3-4 GPU-h). CPU: pilots 5-15 CPU-h on free CPU kernels; engineer 3-5 days (selection rule, retriangulation wrapper, fallbacks, tests).
**Licence.** pycolmap BSD-3; all in-house code. Clean.
**Weakest link.** The unsupervised selection/accept rule: no evidence that agreement-based proxies track camera-centre mAA on look-alike folders.
**Course value.** Medium: "consensus-based multi-hypothesis SfM with learned-free selection" is a defensible original component (weak, but identifiable).

### Candidate 3 (AMBITIOUS): Paper-faithful single-pass 10k re-attempt, gated

**What differs from our failed design (hypotheses, not facts).** Our run: 4k base pass for all folders, then 10k upgrade matching (about 1.4 ks admitted) and remap, count-based swap, DaD detector, covis 0.7, our own retrieval, time guard. Paper: 10k + filter = 74.07 vs 65.65 at 4k [C100]; pipeline unstated, "without extensive tuning" [C101]. Possible differences: detector (RaCo is best in the paper's tables [C102]), covis 0.9 [C101 ETH3D], model input resolution or sparse-to-dense mode at 10k, pair selection, mapper budget (C407). Also our train measurement on admit-all says 10k about -0.3 to -0.5, so the failure is not a hidden-only artefact: *the paper's recipe, whatever it is, is not what we ran* (observed contradiction C305 vs C100).
**Design.** Single pass at 10k per image from the start for the whole dataset (no 4k-then-swap), RaCo or DaD at 10k, covis 0.9, mapper seeds K=2 with consensus (Cand 2 step 3), time-bounded with automatic per-folder 4k fallback only at folder granularity (matching must be paid twice if 4k fallback is needed: reuse the first 4k subset of keypoints, i.e. top-4k by score, to avoid a second extraction).
**Targets.** Fill-unregistered (+3.69 oracle) and pose accuracy (more verified matches); stairs-type folders.
**Expected gain (E).** Conditional on H-04 true: +3 to +8 hidden (paper: +8.4 on its own 4k->10k step [C100]). P(H-04 true for our stack) about 10-20% (E; basis: train admit-all -0.3, hidden -4.81, no mechanism identified). EV about +0.5 to +1.2. Highest upside, lowest probability, highest cost.
**Key assumptions.** H-04, H-07; T4 time: mapper at 10k is 3.6x slower (7.3 vs 2.0 s/image [C303]) so a 9 h notebook is feasible only with single-pass matching and K=1-2 mapper seeds; M11 hidden estimate was already near the edge (about 23-26 ks of 28.2 ks [C308/309]).
**Failure modes.** Another hidden loss (63.23 repeat); timeouts; RaCo weight licence unverified; hidden-only loss unexplained so a repeat teaches little.
**Falsifying evidence.** (i) M14 hidden <= 65 (H-07 false: 10k itself bad on hidden); (ii) pilot train admit-all with RaCo 10k + covis 0.9 on 5 swing folders (stairs, amy, ETs, heritage, lizard) mean delta <= 0 vs M8 with a two-seed requirement.
**Cheapest pilot / stop rule.** After M14: if M14 hidden >= 66 start pilot, else do not start. Pilot GPU about 3-5 GPU-h (matching 5 folders at 10k RaCo; CPU mapping free). Stop if pilot admit-all delta < +1.0 on these 5 folders, or any folder < -3 on both seeds.
**Cost (E).** Pilot 4-6 GPU-h; full hidden attempt 6-8 GPU-h; engineer 4-6 days (detector swap through FlexGlue loader, single-pass pipeline, time control).
**Licence.** DaD weights licence ambiguous (status quo), RaCo unverified, DINOv3 accepted. SuperPoint excluded.
**Weakest link.** That we do not know the paper's recipe; we are guessing the differences.
**Course value.** Low (reproduction), unless a diagnosis emerges.

### Candidate 4 (TARGETED): Rescue unregistered images and failed pairs (rotation, crops, optional feed-forward)

**Mechanism.** After the M8 mapper, list unregistered inlier-cluster images per folder (those assigned to a scene but without pose). For only those images and their top-k covisible registered neighbours: (4a) re-match with 90/180/270 degree rotations (3rd-place IMC2025 trick) and 2x2 crops/half-res multi-view [C208], re-verify, re-run a pycolmap absolute-pose registration into the existing model (absolute-pose refinement is exposed [C003]); (4b, only if 4a leaves a residual) place images with DA3-BASE (Apache-2.0 [C108]) or MapAnything-Apache and Sim(3)-align to COLMAP neighbours; feed-forward poses are worse than feature SfM [C106] and fail on multi-scene graphs [C110], so use only on pairs/subsets inside a single COLMAP model, never for global structure.
**Targets.** Fill-unregistered (+3.69 oracle: stairs +35.8, lizard +5.7, amy +4.6). Concentrated in few folders.
**Expected gain (E).** 4a: +0.3 to +1.0 (basis: oracle +3.69 with 10-30% realistically recoverable; a rescued pose is not GT-accurate). 4b adds +0.0 to +0.4. P(>= +2.4) < 5%.
**Key assumptions.** H-05, H-06; unregistered images are mostly in real scenes (not outliers); rescue does not hurt clustering (adding wrong images to a cluster lowers precision; the oracle "drop wrong" is -1.19 so wrong members cost modestly).
**Failure modes.** Rescued poses have large error (no gain); false registration in look-alike scenes; extra GPU matching time; rotation retries on upright photos produce spurious matches.
**Falsifying evidence.** On train, fewer than 20% of unregistered images become registered after 4a, or the registered ones carry mean position error above the mAA thresholds (check with GT offline).
**Cheapest pilot / stop rule.** Offline on saved train models (CPU for list, GPU about 1-2 h for targeted matching of the unregistered subset only). Stop if train mean delta < +0.3 or stairs/lizard/amy do not improve; skip 4b unless 4a recovers > 30% of the remainder.
**Cost (E).** 1-2 GPU-h pilot; hidden arm adds about 0.3-0.8 GPU-h on top of M8 (small subset); engineer 3-4 days (4a), +3 days (4b).
**Licence.** DA3-BASE Apache-2.0, MapAnything-Apache Apache-2.0 [C108]; pycolmap BSD. Clean.
**Weakest link.** Whether the unregistered images are recoverable by matching changes at all, versus intrinsic content failure.
**Course value.** Medium for 4b (feed-forward rescue in a COLMAP pipeline is an identifiable component).

## Comparison Sketch (qualitative)

| | Cand 1 A/B | Cand 2 CPU stack | Cand 3 10k | Cand 4 rescue |
|---|---|---|---|---|
| Upside | low-medium | low-medium | highest | low |
| P(success) | medium | medium | low | medium-low |
| GPU use | high (full reruns) | low | highest | low |
| Train-to-hidden risk | none (hidden-measured) | folder-monotone design | high (already failed once) | low |
| Distinct audit class | none | pose accuracy | fill + pose | fill |
| Engineer-days | 1 | 3-5 | 4-6 | 3-7 |
| Licence | status quo, RaCo unverified | clean | status quo | clean |

**Honest overall picture.** No candidate has more than about 5% chance alone of delivering the +2.4 needed for 3rd; stacking Cands 1+2+4 could plausibly reach +1 to +3 (E, not additive, large uncertainty). Only Cand 3 has a path to the 77 tier, with a low probability. Gaps to 77.90 (9.9 points) are unlikely to close in 1-2 weeks with any evidence-backed design here.

**Suggested order (not a verdict; the lead decides).** (i) read M14; (ii) free Pilot A of Cand 2 and the CPU pilots (zero GPU quota); (iii) Cand 1 arm 0 as noise calibration, combined with the Cand 2 consensus changes only if Pilot A is positive; (iv) Cand 3 only if M14 >= 66.

## Rejected Ideas

| Idea | Reason |
|---|---|
| GLOMAP/global mapper as the *replacement* mapper | Below incremental COLMAP on ETH3D/IMC2021 bags [C104]; clashes with per-image SIMPLE_RADIAL (view-graph calibration) [C206]; look-alike pairs corrupt rotation averaging. Kept only as one optional hypothesis in Cand 2. |
| Feed-forward model (DA3/MapAnything) as global initialiser | Worse than SfM initialisers, collapses multi-scene graphs [C106, C110]. Only rescue role retained. |
| MASt3R/DUSt3R, VGGT-1B NC, SuperPoint, Doppelgangers++, pi3X | Excluded by user licence decision (brief). Note VGGT-1B-Commercial redistribution on Kaggle unverified [C108]. |
| Learned doppelganger pair classifier (Doppelgangers, XDG) | IMC25 4th place classifier over-filtered and lost on public [C319]; our own drop-wrong oracle is -1.19 [C311]; licences of dependencies unverified [G-02]; train evidence for generic splitting already negative. Not rejected on cost. |
| Matcher ensembles (ALIKED/DISK + LightGlue) | FlexGlue 4.7 points above LoMa-B/LightGlue class [C203]; union diversity untested; adds weights to package and matching time; low prior. Park unless Cand 1 has slack. |
| Further calibration, verification-threshold or pair-count changes | Already rejected on train (shared camera -15 to -16, SIMPLE_PINHOLE -2.45, 2 px about 0, exhaustive about 0, 640 px -0.30) [C300]. |
| Repeating the 10k swap with relaxed time guard or admit-all | Train admit-all already negative [C305]; equal-count rule is the known flaw (C302, M14 pending). Subsumed in Cand 3 gating. |
| Hidden A/B of many parallel toggles at once | Not additive, confounded; one toggle per arm. |
| Using the Kaggle ongoing board as the only evidence for shipping a single lucky run | Winner's curse; require rerun stability. |

## Responses to Critique

None received yet (subagent run; no adversarial-reviewer messages). I pre-register the likely attacks: (1) hidden noise swamps +0.7 effects (answer: arm 0 as first step, stop rule); (2) consensus selection chooses consistent doppelganger merges (answer: count is only a veto; Pilot A tests on train; accept only admit-all positive); (3) the lead's "<1 h quick-save" premise: corrected above, hidden evaluation requires a full rerun [C400].

## Open Questions

1. M14 hidden score (ref 59410170): decides Cand 3 gating.
2. Does a hidden rerun's GPU time count against the weekly quota, and does the "quick-save" file get scored from the save run or the competition rerun? (C406; if the submitted file came from the quick-save run it would contain only the smallest folder mapped plus M8 rows for others? I did not verify; HANDOVER lines 92-97 only.)
3. Does the grade use best or latest score? Changes the value of seed harvesting.
4. Is hidden noise estimable from the two M8 hidden runs already on record (68.04 once)? Only one observation.
5. What detector and covis did the paper use at 10k? Need a direct read of Table 5 caption.
6. RaCo, DaD weight licences.
7. Do saved train models for all 13 folders still exist locally (needed for CPU pilots)? Not checked.

## Messages

None (subagent mode).
