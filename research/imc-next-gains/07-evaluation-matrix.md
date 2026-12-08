# Evaluation Matrix

## Criteria and Weights

Locked 2026-12-06 03:21 (+05:00), before any candidate was scored (`rc.py evaluate --lock-only`).

| ID | Criterion | Weight | 1 means | 5 means |
|---|---|---|---|---|
| gain | Expected hidden-score gain | 0.35 | ≤ 0 or likely negative | plausibly ≥ +2.4 (3rd place) |
| transfer | Transfer robustness / downside safety | 0.20 | repeats a refuted pattern, can lose several points | cannot lose more than noise by construction |
| time | Deliverable in 1–2 weeks by 2 students | 0.15 | > 2 weeks or blocked | ≤ 3 days |
| evidence | Strength of supporting evidence | 0.10 | hypothesis only | measured on our data or this board |
| gpu | Fit to ~30 GPU-h/week and 9 h runtime | 0.10 | needs most of the budget or risks 9 h | free CPU pilots, negligible runtime |
| novel | Identifiable own component (course report) | 0.05 | parameter toggles | clearly original component |
| licence | Licence cleanliness | 0.05 | unverified/restrictive weights | BSD/MIT/Apache or accepted status quo |

Rationale from the brief: score is priority 1 (gain 0.35). The 10k episode showed that train gains can reverse on hidden, so downside safety gets a heavy weight (0.20). The 1–2 week deadline is a hard limit (time 0.15). The "own model" course goal is secondary (0.05). Licence is mostly enforced as a hard exclusion already, so it carries a small residual weight. No cost bonus: GPU use within the half-quota budget is acceptable, and the gpu criterion only measures fit.

## Scoring Rationale

- **A (seed re-draws):** gain 2. It reaches only +0.3 to +0.5 over 68.04, and only if the grading is best-of ([C605]; estimate [C604]). Transfer 5: it cannot lower a best-of score. Evidence 3: seed variance is measured on train [C503, C006], hidden noise is not. Time 5: no engineering. GPU 3: each draw is a full ≈ 3 h rerun [C502], and the quota charge is unverified [C501]. Novel 1.
- **B (precision stack):** gain 3. Its mechanism mirrors the measured 10k damage on already-registered folders [C007, C008], plus BA hardening with small published gains [C103]. Estimate +0.3 to +1.5. Transfer 3: a matching-side change (the class that flipped sign once), with a folder fallback for the BA part. Evidence 3: indirect, from our own arms. Time 4: 2–4 days. GPU 5: CPU pilots on cached matches; deployment is cheaper than M8. Novel 3. Licence 5.
- **C (fragmentation-triggered 10k):** gain 3. Train hindsight +1.15 if only stairs/amy/lizard trigger [C007], but the trigger is fitted on the same folders. Transfer 2: 10k already lost −4.81 on hidden [C005]. Evidence 3. Time 3. GPU 4: cached 10k matches give a CPU pilot, deployment adds matching. Novel 3.
- **D (conservative split):** gain 3: the pool is +3.85 [C311] and the metric's k-fold merge penalty favours splits [C602]. Transfer 2: one false split can cost ≈ 15 points on a folder (amy precedent). Evidence 2: oracle only. Time 3. GPU 5. Novel 4.
- **E (paper 10k re-attempt):** gain 2 with P ≈ 10%. Transfer 1. Evidence 1: recipe unknown [C004]. Time 2. GPU 1: 4–6 GPU-h pilot plus 6–8 per attempt [C514]. Licence 3: RaCo weights unverified [C204].
- **F (rescue):** gain 2 (+0.1 to +0.4 [C608]). Transfer 3. Evidence 1. Time 3. GPU 3. Novel 3.

## Decision Matrix

| Candidate | Tags | gain (0.35) | transfer (0.20) | evidence (0.10) | time (0.15) | gpu (0.10) | novel (0.05) | licence (0.05) | Weighted total |
|---|---|---|---|---|---|---|---|---|---|
| B Precision stack (resolution-aware keypoint budget + BA hardening, folder fallback) | hybrid | 3 | 3 | 3 | 4 | 5 | 3 | 5 | **3.45** |
| A M8 + best-of seed re-draws | baseline | 2 | 5 | 3 | 5 | 3 | 1 | 5 | 3.35 |
| D Conservative metric-aware split | ambitious | 3 | 2 | 2 | 3 | 5 | 4 | 5 | 3.05 |
| C Fragmentation-triggered densification | ambitious | 3 | 2 | 3 | 3 | 4 | 3 | 5 | 3.00 |
| F Targeted rescue of unregistered images | hybrid | 2 | 3 | 1 | 3 | 3 | 3 | 5 | 2.55 |
| E Paper-faithful 10k re-attempt | ambitious | 2 | 1 | 1 | 2 | 1 | 1 | 3 | 1.60 |

Computed by `rc.py evaluate` (work/matrix-result.md). The matrix is decision support, not proof of optimality.

## Sensitivity Analysis

The top place is **weight-sensitive**. The margin between B and A is 0.10, so the two are not clearly separated. Raising the transfer weight by 20% makes A the top candidate, and no other single ±20% change flips the leader. The two candidates do not compete, though. A needs no engineering and uses only submissions. B needs engineering and only free CPU pilots before its first submission. The recommendation is therefore **"B as the engineering track, A as the submission policy"**. D and C come next at 3.05 and 3.00, and both are zero-GPU pilots that can run in parallel with B. E is far behind under every perturbation.

## Conditions That Would Change the Recommendation

- **The grading rule is the latest or a pinned score, not the best.** A loses most of its value, and no exploratory arm may be submitted last.
- **The B1 pilot (EXP-001) shows no mAA gain on ETs, vineyard and the PT folders, or any folder drops more than 1.5.** Drop B1 and promote D/C.
- **The M14 hidden score is ≥ 66.** The swap rule explains much of the 10k loss, which raises C (and possibly E) and lowers H-08's share of the explanation.
- **The M14 hidden score is ≤ 64.** This strengthens C007/H-08: 10k damages already-good folders. B1 gets a higher prior and C a lower one.
- **The D pilot passes the harm bound on all 13 folders and recovers ≥ +1 on vineyard/haiper.** D moves to the top of the second wave.
- **A host clarification or an organiser notebook revealing the 77-point recipe appears.** Re-open E.
