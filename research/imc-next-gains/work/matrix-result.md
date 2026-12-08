| Candidate | Tags | Expected hidden-score gain (0.35) | Transfer robustness / downside safety (0.20) | Strength of supporting evidence (0.10) | Deliverable within 1-2 weeks by 2 students (0.15) | Fit to ~30 GPU-h/week experiment budget and 9 h runtime (0.10) | Identifiable own component for the course report (0.05) | Licence cleanliness (0.05) | Weighted total |
|---|---|---|---|---|---|---|---|---|---|
| Precision stack on cached 4k matches: resolution-aware keypoint budget + final-BA hardening, folder fallback (B) | hybrid | 3 | 3 | 3 | 4 | 5 | 3 | 5 | 3.45 |
| M8 unchanged + best-of seed re-draws on the hidden board (A) | baseline | 2 | 5 | 3 | 5 | 3 | 1 | 5 | 3.35 |
| Conservative metric-aware scene split of merged models (D) | ambitious | 3 | 2 | 2 | 3 | 5 | 4 | 5 | 3.05 |
| Fragmentation-triggered densification (10k only where the 4k model is fragmented/under-registered) (C) | ambitious | 3 | 2 | 3 | 3 | 4 | 3 | 5 | 3.00 |
| Targeted rescue of unregistered images (rotation/crop re-match + absolute-pose registration) (F) | hybrid | 2 | 3 | 1 | 3 | 3 | 3 | 5 | 2.55 |
| Paper-faithful single-pass 10k re-attempt (RaCo, covis 0.9) (E) | ambitious | 2 | 1 | 1 | 2 | 1 | 1 | 3 | 1.60 |

Top: **Precision stack on cached 4k matches: resolution-aware keypoint budget + final-BA hardening, folder fallback**, margin over second place: 0.10 (close call)

Sensitivity (±20% per weight): **recommendation is weight-sensitive**:
- transfer +20% → top becomes M8 unchanged + best-of seed re-draws on the hidden board
