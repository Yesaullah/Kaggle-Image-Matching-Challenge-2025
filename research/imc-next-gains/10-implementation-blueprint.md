# Implementation Blueprint

## Implementation Status

**Implementation has not started.** This run produced research only. No project source file was created or edited, nothing was pushed to Kaggle, and nothing was submitted. Implementation starts only after the user approves the plan; each experiment, push and submission needs its own separate approval.

## Scope

In scope, in priority order:
1. B1: a resolution-aware keypoint budget as a matching-store filter (config-flagged, off = M8 behaviour).
2. B2: a final-BA hardening stage with folder-level acceptance (config-flagged).
3. D: a conservative split stage (config-flagged), if EXP-003 passes.
4. C: a fragmentation trigger with geometric acceptance replacing the count-only rule, if EXP-004 passes. The fix to never accept `partial` remaps applies regardless (G-C).
5. A bundled final notebook built from `scripts/build_m8_run.py` with the passed flags, plus a seed parameter for re-draws.

Out of scope this window: the paper-style 10k re-attempt, feed-forward models, new matchers, learned classifiers, and the NVS-NAR-IQA bonus.

## Milestones

| # | Milestone | Target (from approval day 0) | Exit criterion |
|---|---|---|---|
| M-1 | Grading rule confirmed (best vs latest/pinned); M14 hidden score read | day 0–1 | written answer from the rubric/instructor; Kaggle score |
| M-2 | EXP-001/002/003 kernels built, dry-run locally on one small folder, pushed (CPU) | day 1–3 | kernels COMPLETE, results tables written |
| M-3 | Pilot verdicts against the success criteria in 09; EXP-004 if the M14 gate allows | day 3–5 | decision-log entries |
| M-4 | EXP-005 GPU confirmation of the B1 winner (only if EXP-001 passed) | day 5–6 | prefix vs real re-match within ±0.3 |
| M-5 | Bundle notebook built, quick-save variant, timing check, first hidden submission | day 6–8 | valid CSV, hidden score |
| M-6 | Re-draws / second bundle per the submission policy; final selection | day 8–14 | best score locked; report numbers frozen |

## Work Breakdown

| WBS | Task | Owner (suggested) | Effort (estimate) |
|---|---|---|---|
| 1.1 | `imc/matching.py`: `prefix_filter(matches, K_i, K_j)` and K(L) policy in config (`matching.kp_budget`) | either student | 0.5 d |
| 1.2 | `scripts/build_m11_arms.py`: arm kind `kbud` (prefix budget), seeds | either | 0.5 d |
| 2.1 | `imc/refine.py`: retriangulate + robust global BA + acceptance check; `colmap.refine` config block | student A | 1–1.5 d |
| 2.2 | global-mapper arm (≤ 30 images) in the arms kernel | student A | 0.5 d |
| 3.1 | `imc/split.py`: track graph per model, bisection, frozen thresholds, relabel only | student B | 1–1.5 d |
| 4.1 | `imc/runner.py`: reject `partial` remaps; geometric acceptance in `safe_csv.replace_folder` (registered superset + reprojection check) | student B | 0.5–1 d |
| 4.2 | trigger rule for C (registered fraction / largest-model share) | student B | 0.5 d |
| 5.1 | `build_m8_run.py` flags for B1/B2/D/C + seed; quick-save variant | either | 0.5 d |
| 6.1 | Tests (below) and docs (`docs/M15.md`), MODULES.md rows | both | 1 d |

## Interfaces and Contracts

- `matching.kp_budget`: `{mode: off|fixed|by_native_size, k_fixed: int, k_min: 1024, k_max: 4096, ref_long_side: 1024}`. Contract: with `mode: off`, assembled matches are byte-identical to M8.
- `prefix_filter(store, kp_budget) -> store`: keeps match rows where `idx_i < K_i and idx_j < K_j`. The indices stay valid because the keypoints are a score-sorted prefix (`imc/cache.py:128`).
- `refine.run(reconstruction, cfg) -> (reconstruction', report)`: report = `{accepted: bool, reason, mre_before, mre_after, n_reg_before, n_reg_after}`. The caller writes the M8 rows if `accepted` is false.
- `split.propose(reconstruction, cfg) -> list[labels] | None`: never changes poses; `None` means keep as is.
- `safe_csv.replace_folder(..., require_superset=True, max_mre_ratio=1.0)`: rejects `partial` and any non-superset registration.
- Every stage is folder-local and exception-safe. An exception means M8 rows for that folder (gap-investigator robustness rules 1, 2 and 6).

## Testing Strategy

- **Unit:** prefix_filter identity at K = n_cheap; K(L) policy table; refine acceptance logic on a synthetic reconstruction; split never fires on a single-blob graph; `replace_folder` rejects `partial` and non-superset results.
- **Regression:** with every flag off, the notebook CSV equals the M8 CSV on train (byte-identical rows for fixed seeds), using the existing harness check pattern (8/9 exact in M10).
- **Pilot evaluation:** official scorer per folder, mAA and clustering separately, two seeds, admit-all (no time guard), paired against k4s0/k4s1. Promotion rules are in 09 › Success and Failure Criteria.
- **Timing:** a quick-save dry run plus a slow-folder rehearsal before any hidden submission. The bundle must finish well inside `map_end` (M8 ≈ 3 h hidden).
- **Hidden:** one bundle submission first. Re-draws only under a confirmed best-of rule. Never submit an exploratory arm last if the rule is latest/pinned.
