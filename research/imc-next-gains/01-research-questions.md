# Research Questions and Search Strategy

## Research Questions

| ID | Question | Owner | Why it matters |
|---|---|---|---|
| RQ-01 | What do the 77-point entries (Lindenberger 77.90, ワンジェ 77.16) and other ongoing-board teams do? Any writeups, discussions, notebooks, talks, papers (FlexGlue v2, follow-ups) since Oct 2026? | implementation-analyst | The 9-point gap is the main prize; their recipe bounds what is achievable. |
| RQ-02 | What exactly did the FlexGlue paper do to reach 74.07 on this board (pipeline, mapper, thresholds, pairs, keypoints, resolution, rotation, any post-processing)? Which settings differ from ours? | literature-researcher | Our 4k beats their 4k (68.04 vs 65.65) but our 10k lost on hidden; the gap to their 10k is unexplained. |
| RQ-03 | Which SfM back-ends (COLMAP 3.12/4.x global mapper = GLOMAP, InstantSfM, other 2025–26 global/hybrid SfM, pose refinement such as pixel-perfect/featuremetric or track refinement) report better pose accuracy than incremental COLMAP on IMC-like data, with permissive licences and T4/9 h feasibility? | literature-researcher | Audit: correct registered poses would add +13.3 train points — the largest lever. |
| RQ-04 | Which permissively licensed feed-forward 3D models (DA3-BASE / DA3 variants, MapAnything-Apache, VGGT-1B-Commercial terms, others from 2026) can help as initialiser, rescuer or pose refiner for IMC folders, and what do IMC 2025 top solutions / later papers report for such hybrids? | literature-researcher | Highest-upside "new direction". |
| RQ-05 | What did IMC 2025 top-10 solutions (original competition) find to work/not work: matcher ensembles, crops, rotations, clustering, mapper settings, multiple reconstructions? Which pieces are licence-compatible and not yet tried by us? | implementation-analyst | Cheap proven ideas transfer. |
| RQ-06 | Why did 10k improve train (+1.48) but lose 4.81 on hidden? Use project files (run reports, time guard, folder replacement rules, per-folder train deltas). Candidate causes: time-guard truncation on larger hidden folders, equal-count swaps, mapper variance, distribution shift. | gap-investigator | Every recommendation depends on train→hidden transfer. |
| RQ-07 | Which failure classes in our audit (pose accuracy, scene merging, fragmentation, unregistered) remain unaddressed after the rejected experiments, and what negative results exist in the literature for each candidate fix? | gap-investigator | Avoid repeating dead ends. |
| RQ-08 | Matcher ensembles / complementary features under permissive licences (ALIKED+LightGlue, DISK+LightGlue, RoMa v2 refiner, dense matchers with permissive weights) — reported IMC gains and costs on T4. | implementation-analyst | Independent signal for low-texture / failing pairs. |
| RQ-09 | Scene disambiguation / clustering methods with permissive licences beyond the rejected graph splits (e.g. track-based doppelganger detection, learned pair classifiers, FlexGlue's own filter thresholds). | gap-investigator | Clustering term + merged scenes (vineyard/haiper oracle +3.85). |
| RQ-10 | Design ≥ 3 genuinely different candidates (baseline, ambitious, hybrid) with assumptions, evidence and failure modes. | solution-architect | Phase 4. |
| RQ-11 | Effort, T4/9 h runtime, GPU-hour cost and risk of each candidate within 1–2 weeks and ~30 GPU-h/week. | feasibility-analyst | Phase 4–7. |
| RQ-12 | Attack the preferred candidate and the key claims (train→hidden transfer, timing, licences). | adversarial-reviewer | Phase 5. |
| RQ-13 | Re-check all high-impact claims against primary sources. | evidence-verifier | Phase 6. |

## Search Strategy

- **literature-researcher** (S100–S199): Semantic Scholar + arXiv + web. Queries: "FlexGlue", "image matching challenge 2025", "global structure from motion 2025", "GLOMAP", "InstantSfM", "feed-forward reconstruction pose accuracy", "Depth Anything 3 camera pose", "MapAnything", "VGGT bundle adjustment", "track refinement structure from motion", "detector-free structure from motion", "featuremetric refinement". Seeds: FlexGlue arXiv 2610.32976; GLOMAP (Pan et al. 2024); DA3 tech report; MapAnything; VGGT; Detector-free SfM (He et al. CVPR 2024). Recency: 2024–2026, emphasis on 2025–26.
- **implementation-analyst** (S200–S299): Kaggle (competition discussion and writeups for IMC 2025 and IMC 2025 ongoing), GitHub (cvg/FlexGlue issues/commits, colmap releases, pycolmap global mapper API, LightGlue, ALIKED), web. Queries: "image-matching-challenge-2025 solution", "imc 2025 writeup", "FlexGlue kaggle", "Lindenberger kaggle", "colmap global_mapper pycolmap".
- **gap-investigator** (S300–S399): project files (HANDOVER.md, docs/*.md, build/m10/audit_run/m10_out/audit.md, build/m11/table*.md, build/m11/run_v2/, build/m14/, configs/default.yaml) + targeted novelty/negative-result searches.
- **solution-architect** (S400–S499), **feasibility-analyst** (S500–S599), **adversarial-reviewer** (S600–S699), **evidence-verifier** (S700–S799): evidence registry, project files, targeted lookups.

## Inclusion and Exclusion Criteria

Include: primary papers, first-party repos, Kaggle writeups by the teams themselves, official docs; results on IMC 2023–2025, PhotoTourism, ETH3D, MegaDepth-style pose benchmarks. Exclude as candidate components (but keep as evidence): anything with non-commercial weights/code (user decision). Forum posts only as ecosystem signals (`primary: false`).

## Coverage Plan

Foundational (COLMAP incremental, global SfM), SOTA 2025–26 (FlexGlue, GLOMAP/COLMAP 4 global mapper, feed-forward 3D), IMC solution writeups 2023–25, negative results (winner's GLOMAP/VGGT failures, our own rejected arms), implementations and licences, Kaggle feasibility.
