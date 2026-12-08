# Agent Review and Dissent

## Review Process

Deep mode was requested, but the deep-mode agent-team gate was **closed** (`rc.py deep-mode status`: agents or guard hook changed since verification). No agent team was created. The deep role set ran as **ordinary Sonnet subagents**: literature-researcher, implementation-analyst, gap-investigator, solution-architect, feasibility-analyst, adversarial-reviewer and evidence-verifier, recorded with `rc.py team --launched false --mechanism subagents`. Cross-examination was **lead-mediated critique, not peer-to-peer**. The adversarial reviewer received the architect's designs, the feasibility report and the lead's new evidence, and attacked them in writing. The architect pre-registered responses to three expected attacks. No second architect call was made, so the lead adjudicated each objection against the evidence. The lead (Opus) ran four checks of its own during the review:
- FlexGlue Table 5 / §4.5 read directly [C004]
- FlexGlue pin vs upstream head [C001]
- best-of-seeds pilot [C006]
- 10k mAA/clustering decomposition and detector upsampling [C007, C008]

## Cross-Examination Record

| # | Challenger → target | Claim challenged | Response / evidence | Outcome |
|---|---|---|---|---|
| X1 | lead → brief framing | "Quick-save gives < 1 h hidden arms" | Architect: the competition rerun maps all folders [C400, verifier: `m14_quick.py:159` branches on `is_rerun()`] | Lead accepted: each hidden arm is a full ≈ 3 h rerun [C502]. |
| X2 | adversarial (O1/O2) → architect Cand 1 | +0.7 single-run acceptance rule | Noise ≈ 0.4/run, 0.58/difference; ≈ 11% false accept per null arm [C604]. Architect's pre-registered answer: run a noise arm first | Rule dropped. Hidden arms become bundles + re-draws (candidate A). |
| X3 | adversarial (O5/O6) → architect Cand 2 step 3 | Consensus/medoid seed selection | Lead ran pilot A: oracle +0.60, selectors −0.18/−0.11 [C006, verifier: reproduces; equal counts in 9/13 folders] | Medoid **rejected**. |
| X4 | adversarial (O7) → Cand 2 step 4 | Keystone-style refinement adds value | COLMAP already ends with global BA + retriangulation. Most of the pose pool is gross failure [C603]. Keystone's IMC2021 gains are small and on a different metric [C103] | Kept as a small CPU pilot inside B (B2). Expectation lowered. |
| X5 | adversarial (O8a) → plan | Missed option: use 10k matches only to refine 4k poses | Lead's decomposition: 10k lowers mAA at identical registration (ETs −9.94, PT −0.15 to −4.89, vineyard −4.11) [C007] | **Rejected** by lead evidence. It reversed the reviewer's lead idea and produced H-08 / candidate B1 (fewer, better-localised keypoints). |
| X6 | adversarial (O10) → architect Cand 3 | 10k re-attempt | Recipe unknown [C004]. Train admit-all ≈ −0.5 [C305, verifier: −0.53]. Hidden −4.81 [C005]. Paper's 4k < ours [C609] | Rejected as specified (E). Re-scoped as fragmentation-triggered C, gated. |
| X7 | adversarial (O9) → plan | Missed candidate: conservative split | Metric charges merges k-fold [C600–C602]. Oracle +3.85 [C311]. Prior rule broke amy | Added as candidate D, zero-GPU pilot with a harm bound on all 13 folders. |
| X8 | adversarial (O12) → Cand 4 | Rescue reaches the +3.69 pool | 75% of the pool is stairs fragments, and only the largest fragment is scored [C608] | Rescue kept low (F). Feed-forward 4b dropped. |
| X9 | adversarial (O15/O16) → plan | Missed: seed re-draws on a best-of board | 68.04 persisted after the later 63.23 [C605]. Grading rule unconfirmed | Added as candidate A, conditional on the grading rule. |
| X10 | evidence-verifier → literature-researcher (C104) | "GLOMAP below COLMAP" | GLOMAP wins on IMC2021 5–10-image bags and Aachen DB in Keystone's tables. It loses on ETH3D, 25-image bags and SMERF | C104 → partially_verified. The global mapper is reinstated as a small-folder pilot arm (B3). |
| X11 | evidence-verifier → feasibility (C505) | "3.6 GPU-h" for 640 matching | 13,013 s wall on two T4s ≈ 7.2 physical GPU-h | Partially verified. Quota arithmetic uses physical hours. |
| X12 | evidence-verifier → gap-investigator (C317) | Contention/time-out "tested" | They were reasoned from train timings, not tested on hidden | Partially verified. Wording kept as hypothesis. |

## Adversarial Critique of Preferred Approach

Preferred: **B, the precision stack**, with A as the submission strategy. The strongest objections:
1. **B1 is a matching-side change**, the class that failed to transfer once (10k). Its support is indirect: it mirrors the 10k damage [C007] and the 640 px upsampling [C008]. Nobody has measured fewer keypoints improving anything. If the hidden folders have more high-resolution imagery than train, a density cut could remove useful matches. The folder fallback does not protect against a uniform sign flip, because the change applies before mapping.
2. **The pilot is approximate.** Filtering cached 4k matches to a keypoint prefix is not identical to running FlexGlue with K queries: mutual assignment can change. A positive pilot must be confirmed by a real re-match on GPU (≈ 2–3 h) before any submission.
3. **Train is a weak judge.** Even a clean +1 train gain is one more train→hidden bet. The mitigation is to submit B as a bundle and keep A's re-draws on the M8 lineage, so the best-of score cannot fall.
4. **Small pool.** Folders like ETs and vineyard are 2/13 on train. Hidden composition is unknown. A realistic B gain may be +0.3 to +0.8.
5. **B2 may be null.** COLMAP's final BA already does most of it (X4).

## Unresolved Disagreements

1. **Does any 10k work deserve GPU this window?** Adversarial: only with a mechanism plus the M14 gate. Architect: a gated pilot is worth it for the only route toward the 77 tier. Lead: no GPU for paper-style 10k (E). A CPU-only test of fragmentation-triggered 10k (C) on cached matches is acceptable. Unresolved.
2. **Is the conservative split (D) in scope?** Gap-investigator: earlier splitting "not generic". Adversarial: yes, with a harm bound. Lead: pilot only. Its expected value is plausible, but one false split costs ≈ 15 points on a folder.
3. **Variance-seeking on a best-of board (A).** A value judgement for the user once the grading rule is confirmed. The reviewer recommends it. The architect warns of winner's curse for any claim of true gain.
4. **Global mapper (B3).** The literature-researcher framed it negatively. The verifier showed small-bag wins. It stays a minor arm.
5. **Unexplained hidden residual (G-B).** C007 makes a mechanism plausible (losses on already-registered folders). The gap-investigator's ≈ −4.3 residual is still not fully accounted for. The pending M14 score is the next discriminator.

## Changes Made After Review

- Dropped the multi-seed medoid selector (X3 → D-003) and the 10k-as-refiner idea (X5 → D-004).
- Added candidate B1, the resolution-aware keypoint budget, from the lead's decomposition triggered by O8 (X5 → D-005).
- Added D (conservative split, X7) and A (best-of re-draws, X9). Re-scoped the 10k re-attempt into the CPU-only, gated C (X6 → D-006).
- Replaced single-toggle hidden A/B with bundles and re-draws (X2 → D-008).
- Reinstated the global mapper as a small-folder pilot arm (X10 → D-007).
- Lowered expectations for BA refinement (X4) and rescue (X8). Dropped feed-forward rescue for this window.
- Corrected the brief's quick-save framing: every hidden arm is a full rerun (X1).
