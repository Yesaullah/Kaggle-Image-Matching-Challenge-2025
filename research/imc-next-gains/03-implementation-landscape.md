# Implementation Landscape

## Summary

Nothing public reveals the recipes of the 77-point entries: no public notebook for the ongoing competition has run since 2026-06-13 (observed [C002]), Kaggle discussion and write-up pages were unreadable to web tools (observed [C214]), and the FlexGlue repository has no IMC/Kaggle script (observed, partially verified [C201, C202]). The most useful observation is that **every solver primitive needed for the refinement and multi-hypothesis candidates is already in the pycolmap 4.2.1 wheel we ship** — `global_mapping` (GLOMAP), `bundle_adjustment`, `triangulate_points`, `IncrementalTriangulator`, absolute-pose refinement, reconstruction alignment and pose-prior BA (observed [C003], wheel facts [C206, C207]). Second matchers with clean licences exist (ALIKED/DISK + LightGlue, [C212]) but have no IMC25 evidence and lost to FlexGlue as a class (LoMa-B 57.01 vs FlexGlue 61.74 private, reported [C203]). Full worker narrative: `work/implementation-analyst.md`.

## Repositories and Tools

| Source | Role for us | Observed state (2026-12-06) |
|---|---|---|
| cvg/FlexGlue [S200] | Current matcher | MIT code; `flexglue.pth` embeds DINOv3 backbone under DINOv3 licence [C200]; last commit 2026-11-10 `9992029` [C201]; our pin equals that head (observed [C001]). Issue #19 asks for a COLMAP/GLOMAP SfM pipeline, unanswered [C202]. |
| colmap/colmap, pycolmap 4.2.1 [S203–S205, S003] | Mapper, BA, triangulation | GLOMAP integrated as the global mapper since 4.0.0; multi-component global output since 4.2.0 [C206]; BSD-3; Linux cp310–cp314 wheels [C207]; local introspection confirms the Python API [C003]. |
| colmap/glomap [S206] | — | Archived 2026-03-09; do not use standalone. |
| cvg/LightGlue [S213], ALIKED, DISK | Optional second matcher | Apache-2.0 code and weights; ALIKED BSD-3, DISK Apache-2.0; SuperPoint excluded (restrictive) [C212]. |
| Parskatt/RoMaV2 [S212] | Dense refiner (already inside FlexGlue) | MIT except DINOv3; weight licence not stated [C211]. |
| Parskatt/DaD [S214], davnords/LoMa [S215] | Detector / alternative matcher | MIT code; weight licences not stated [C213]. |
| yangyefd/IMC2025 [S210] | 8th-place reference | Apache-2.0; selects among several COLMAP reconstructions by registered count, track length, reprojection error; cycle-consistency pair filter; uses SuperPoint (excluded) [C209]. |
| Makkkelyie/kaggle-image-matching [S211] | Weak third-party baseline | No visible licence; min_num_matches 200 beat 15 on its own local metric only [C210]. |
| xtcpete/xdg [S317] | Permissive doppelganger classifier | Apache-2.0 repo; vendors DA3 (licence not read) [C314]. Author handle matches an IMC25-ongoing board competitor (observation; relevance unknown). |

## Maturity and Maintenance

FlexGlue is young (14 commits, 3 open issues, 8 open PRs [C201]); our pin is current, so no pending upstream fix applies [C001]. COLMAP/pycolmap is mature and actively released; the global mapper is newer (4.0–4.2) and its multi-component mode arrived in 4.2.0 with a regression fixed in 4.2.1 [C206] — treat it as less battle-tested than the incremental mapper. LightGlue is mature (4.9k stars, 95 open issues [C212]). Third-party IMC repos are small, single-author and unmaintained [C209, C210].

## Reproducibility Notes

- The paper's 74.07 is not reproducible from public artefacts: recipe unstated [C004], no script [C202]. Our attempt diverged (63.23 [C005]).
- Our own pipeline is reproducible on train (4k seed means 73.32 / 73.93 / 73.36, range 0.61 [C310]) but train→hidden transfer has failed once in sign (10k [C302, C005]).
- The M8 hidden rerun took about 3 h (reported in project docs [C308]), so ≈5 h of the 9 h limit is unused at 4k — room for extra CPU stages (refinement, extra hypotheses) without touching matching.
- pycolmap function parity between the local Windows wheel and the Kaggle Linux wheel is assumed (same version string), not re-checked [C003].

## Licensing

Excluded by user decision: MASt3R/DUSt3R (1st and 5th place original), SuperPoint (2nd place, yangyefd), VGGT non-commercial, π³X weights, Doppelgangers++. Clean: COLMAP/pycolmap BSD-3, LightGlue Apache-2.0, ALIKED BSD-3, DISK Apache-2.0, DA3-BASE and MapAnything-Apache Apache-2.0 [C108]. Ambiguous (weights licence unstated): DaD (already used), RaCo, RoMaV2, LoMa [C211, C213]. Status quo accepted by the user: FlexGlue's DINOv3 backbone [C200]. VGGT-1B-Commercial: custom AUP licence behind a gated login; Kaggle redistribution unverified [C108] — treat as excluded unless the user rules otherwise.

## Coverage and Limitations

Read via WebFetch summaries (numbers spot-checked by lead only for FlexGlue and pycolmap). Not accessible: all Kaggle discussion/write-up pages [C214], speakerdeck, GitHub MCP (401). COLMAP changelog read to 100k of 236k characters. Last-commit dates missing for LightGlue, RoMaV2, DaD, LoMa. No Kaggle T4 timings for ALIKED/LightGlue, DA3 or MapAnything were found.
