# Decision Log

## Decisions

### D-001 — 2026-12-06 — Exclude non-commercial weights and code
- **Decision:** MASt3R/DUSt3R, VGGT-1B non-commercial, VGGT-Ω, SuperPoint, π³X weights and Doppelgangers++ are not candidates.
- **Alternatives:** include but flag; treat as allowed.
- **Rationale:** User answer to the questionnaire (Kaggle rule 6(c) risk; M9 was held for the same reason).
- **Evidence:** brief; [C108] (licence landscape).
- **Decider:** user.

### D-002 — 2026-12-06 — Run deep mode as subagents
- **Decision:** The deep role set runs as ordinary Sonnet subagents with lead-mediated critique.
- **Alternatives:** an agent team.
- **Rationale:** The deep-mode gate is closed (teammate guard unverified).
- **Evidence:** `rc.py deep-mode status`.
- **Decider:** lead, per skill rule.

### D-003 — 2026-12-06 — Reject multi-seed medoid/consensus selection
- **Decision:** Remove seed selection from the hybrid candidate.
- **Alternatives:** keep it as a step in the CPU stack.
- **Rationale:** Oracle best-of-3 is only +0.60 on train and label-free selectors lose (−0.18/−0.11); registered counts are equal in 9/13 folders.
- **Evidence:** [C006] (verified by evidence-verifier).
- **Decider:** lead.

### D-004 — 2026-12-06 — Reject "use 10k matches to refine 4k poses" (adversarial O8a)
- **Decision:** Not pursued.
- **Alternatives:** CPU pilot with cached 10k matches.
- **Rationale:** At identical registration, 10k lowers mAA (ETs −9.94, PT −0.15 to −4.89, vineyard −4.11), so adding those matches to BA is expected to hurt.
- **Evidence:** [C007].
- **Decider:** lead.

### D-005 — 2026-12-06 — Adopt H-08 and candidate B1 (resolution-aware keypoint budget)
- **Decision:** B1 is the primary engineering bet.
- **Alternatives:** BA-only refinement (B2); split (D); triggered 10k (C).
- **Rationale:** It is the mirror image of the measured 10k damage. Our detector upsamples 640 px images 1.6×. Zero-GPU pilot.
- **Evidence:** [C007, C008].
- **Decider:** lead (recommendation; user approval pending).

### D-006 — 2026-12-06 — No GPU for a paper-style 10k re-attempt this window
- **Decision:** Candidate E is rejected as specified. C replaces it as a CPU pilot gated on the M14 score.
- **Alternatives:** a gated GPU pilot (architect).
- **Rationale:** The recipe is unknown. Train admit-all is negative, and hidden scored −4.81. The paper's 4k is below ours.
- **Evidence:** [C004, C304, C305, C005, C609].
- **Decider:** lead; the architect's dissent is recorded in 06.

### D-007 — 2026-12-06 — Reinstate the global mapper as a small-folder pilot arm only
- **Decision:** B3 is an optional arm inside EXP-002.
- **Alternatives:** reject outright (literature-researcher framing); use it as the replacement mapper.
- **Rationale:** The verifier found GLOMAP wins on IMC2021 5–10-image bags but loses on ETH3D, 25-image bags and SMERF.
- **Evidence:** [C104] (partially verified), [C003].
- **Decider:** lead.

### D-008 — 2026-12-06 — Hidden-board use: bundles plus best-of re-draws, not single-toggle inference
- **Decision:** Drop the +0.7 single-run acceptance rule.
- **Alternatives:** the architect's sequential single-toggle A/B.
- **Rationale:** The noise lower bound is ≈ 0.4/run, 0.58/difference, giving an ≈ 11% false-accept rate per null arm. Each arm is a full ≈ 3 h rerun.
- **Evidence:** [C604, C502, C400].
- **Decider:** lead (conditional on the grading rule, R-04).

### D-009 — 2026-12-06 — Final ranking
- **Decision:** B 3.45 > A 3.35 > D 3.05 > C 3.00 > F 2.55 > E 1.60. The result is weight-sensitive (transfer +20% → A). B and A are adopted together.
- **Alternatives:** see 07.
- **Rationale:** Locked criteria (gain 0.35, transfer 0.20, time 0.15, evidence 0.10, gpu 0.10, novel 0.05, licence 0.05).
- **Evidence:** 07; work/matrix-result.md.
- **Decider:** lead.

## Superseded Decisions

- **Superseded by D-003:** the architect's Candidate 2 step 3 ("consensus/medoid over K seeds").
- **Superseded by D-008:** the architect's Candidate 1 acceptance rule ("accept a toggle at hidden Δ ≥ +0.7").
- **Superseded by D-006:** the architect's Candidate 3 ("paper-faithful 10k re-attempt, gated on M14 ≥ 66, GPU pilot").
- **Superseded by X1 (06):** the lead's initial brief framing that "a quick-save notebook gives a submittable hidden arm in < 1 GPU-h". The competition rerun maps all folders [C400].
- **Revised by D-007:** the literature-researcher's "a global mapper is unlikely to help".
