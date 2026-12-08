# Risks and Contingencies

## Risk Register

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R-01 | Train gains do not transfer to hidden again (10k precedent: +1.48 → −4.81) | high | high | Require two seeds, admit-all, no folder < −1.5. Folder-level M8 fallback. Keep the M8 lineage as the best-of floor (A). |
| R-02 | B1 (fewer keypoints) is a matching-side change and flips sign on hidden | medium | medium–high | Confirm with a real re-match (EXP-005). Submit as a bundle only after train passes. Keep M8 re-draws. |
| R-03 | Hidden noise (≈ 0.4–0.6, lower bound) is mistaken for signal | high | medium | No single-run acceptance below ≈ +1. Treat hidden as best-of exploration, not inference [C604]. |
| R-04 | The grading rule is latest/pinned, not best | unknown | high | Confirm first (M-1). If latest, the final submission must be the most robust bundle, not a lucky draw. |
| R-05 | The conservative split fires on a single-scene folder (amy −14.85 precedent) | medium | high on that folder | Frozen thresholds, harm bound on all 13 folders, zero false splits required. |
| R-06 | The fragmentation trigger (C) is overfitted to stairs/amy/lizard | high | medium | Accept only if it holds on both 10k seeds and never fires on PT/ETs. Gate on the M14 result. |
| R-07 | Kaggle queue stalls / 2-session GPU cap delay hidden runs | medium | medium | Pilots run on CPU kernels. Order GPU jobs before day 1. Cancel stuck versions via the website (HANDOVER precedent) [C500]. |
| R-08 | Hidden reruns consume GPU quota (unverified) | unknown | medium | Read the `kaggle` quota before and after one rerun [C501]. Cap re-draws accordingly. |
| R-09 | Cached Kaggle outputs (matches, diag reconstructions) are missing or expired | low–medium | medium | Check kernel outputs first. Re-map k4s0 on CPU if needed (≈ 4.7k s [C504]). |
| R-10 | Local machine memory limits block dry runs | medium | low | Dry-run a single small folder only. Heavy work stays on Kaggle (project rule). |
| R-11 | B2 refinement silently moves good cameras | low–medium | medium | The acceptance gate requires an unchanged registered set and non-worse reprojection error. Score per folder. |
| R-12 | Licence questions (DaD/RaCo weights) surface late | low | medium | No new weights are introduced. RaCo is not used. |

## Contingencies

- **All CPU pilots fail (EXP-001–004 null or negative):** stop engineering. Use the remaining days for (i) M8 seed re-draws if best-of, and (ii) the report, documenting the negative results (C006, C007, the 10k decomposition). Those negative results are themselves report material.
- **The M14 hidden score is ≥ 66:** count-based swaps were the main harm. Prioritise EXP-004 (C) with geometric acceptance, and consider a gated hidden test of C.
- **The M14 hidden score is ≤ 64:** 10k harms already-good folders on hidden. This reinforces H-08: prioritise B1 and drop C.
- **The bundle scores below 67.5 on hidden:** revert to M8-lineage submissions only. Do not iterate on the bundle without new train evidence.
- **The grading rule is latest/pinned:** make the last submission the safest bundle (or M8) and run exploratory arms earlier.

## Early Warning Signals

- An EXP-001 gain that comes from one folder or one seed (the amy pattern) means the signal is untrustworthy.
- Prefix-filtered and real re-match results differ by > 0.5 (EXP-005) means the B1 pilot conclusions are invalid.
- A pilot raises the registered count but lowers mAA (the heritage pattern [C306]) means the acceptance rule is too loose.
- A hidden bundle run takes noticeably longer than M8's ≈ 3 h means a time-guard risk on larger hidden folders.
- A queued kernel shows no log after ~30 min means a queue stall (HANDOVER precedent). Cancel and re-push.
- Two consecutive hidden arms below 68.04 mean we are spending submissions on noise. Pause and reassess.
