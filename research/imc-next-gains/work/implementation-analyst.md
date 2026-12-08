# Implementation Analyst findings (RQ-01, RQ-05, RQ-08, GLOMAP check)

Observation date for everything below: 2026-12-06. Sources were read through WebFetch (a small model summarises the page), so exact numbers should be spot-checked by the lead before they drive decisions. Evidence IDs refer to implementation-analyst-evidence.json.

## Headline findings

1. **The FlexGlue paper itself reports a large 10k gain on the ongoing board** [S207][C203]: ongoing 65.65 (4k + FlexGlue filter) to 74.07 (10k + filter), against a top 2025 leaderboard entry of 65.56. The table does not state which detector the 10k row uses, nor mapper, retrieval or rotation settings [C205]. Our DaD 10k run went the other way on hidden (63.23 vs 68.04). The paper's own 4k numbers (65.65 ongoing) are close to our 68.04, so our 4k pipeline is roughly at paper level; the 77-point entries are plausibly the 10k recipe plus something we lack. Cause of our 10k failure is not explained by anything I found. Candidate explanations (all untested, hypotheses): a different detector in the paper's 10k row (SuperPoint is NC and excluded for us), mapper/timeouts behaving differently at 10k (e.g. our verification or mapper with 2.5x the matches), or a FlexGlue code bug fixed upstream (see C201). Recommend the lead check the paper Table 5 and caption directly.
2. **No first-party Kaggle/IMC script exists**. FlexGlue repo has 14 commits, last 2026-11-10, no Kaggle config, no releases on the repo itself [S200][S201][C201]. Issue #19 (Colmap/Glomap pipeline) is a third-party link with no replies [S202][C202].
3. **GLOMAP is already in the wheel we use**. pycolmap 4.2.1 includes the global mapper, with multi-component output since 4.2.0; the standalone GLOMAP repo is archived [S204][S205][S206][C206][C207]. Zero install cost, but global mappers need clean relative rotations; look-alike scenes are the hazard, and COLMAP says the global mapper calibrates intrinsics through view-graph calibration (this clashes with our SIMPLE_RADIAL-per-image finding). Untested on IMC; no evidence of gain found.
4. **Original IMC2025 top-10 secondary summaries**: pair selection decided rankings; all top teams used COLMAP, tuned parameters gave no consistent gain; crop/multi-resolution, rotation retry and multiple matchers were common [S208][S209][C208]. No quantified ablations were found in any source I could read. The only ablation-like numbers are from a weak third-party repo (min_num_matches 200 beat default 15 by about 0.05 on its own local metric) [S211][C210].

## Repositories Assessed

| ID | repo | official? | licence | last commit / activity (observed 2026-12-06) | maturity notes |
|---|---|---|---|---|---|
| S200-S202 | cvg/FlexGlue | yes (matcher authors) | code MIT; flexglue.pth includes DINOv3 backbone under DINOv3 licence; rest MIT | 2026-11-10 (9992029); 14 commits; 382 stars; 3 open issues, 8 open PRs | no IMC recipe; ONNX v0.1 models; fixes #16 and #18 in Nov |
| S203-S205 | colmap/colmap + pycolmap | yes | BSD-3-Clause (pycolmap) | 4.2.1 released 2026-09-29; 4.3.0.dev0 pre-release exists | global mapper + multi-model since 4.2.0 |
| S206 | colmap/glomap | yes, deprecated | BSD-3-Clause | archived 2026-03-09 | migrated into COLMAP; do not use standalone |
| S213 | cvg/LightGlue | yes | Apache-2.0 (SuperPoint NC; DISK Apache; ALIKED BSD-3) | last commit date not shown; 4.9k stars, 95 open issues, no releases | the base for ALIKED/DISK ensembles |
| S212 | Parskatt/RoMaV2 | yes | MIT except DINOv3; weight licence not stated | date not shown; 796 stars, 30 open issues | no T4 cost data found |
| S214 | Parskatt/DaD | yes | MIT code; weight licence not stated (ambiguous) | date not shown; 115 stars, 5 issues | our current detector |
| S215 | davnords/LoMa | yes | MIT; matcher Apache-2.0; weights licence not explicit | changelog 2026-11-17; 518 stars | LoMa-B below FlexGlue in paper; LoMa-R rotation invariant |
| S210 | yangyefd/IMC2025 | third-party (8th place) | Apache-2.0 | date not shown; 75 commits, 6 stars | multi-reconstruction selection, cycle-consistency filter; uses SuperPoint |
| S211 | Makkkelyie/kaggle-image-matching | third-party | not shown (flag as missing) | 8 commits, 1 star | ALIKED+LightGlue baseline, min_num_matches sweep |

## Reproducibility Signals

- FlexGlue: ONNX CI check exists (commit d3bc26c) [S201]; paper reports only runtime on a 4090, not Kaggle T4 [C205]. Whether the paper numbers reproduce on Kaggle: unknown. Our 4k number exceeding the paper's ongoing 4k value (68.04 vs 65.65) is consistent but not comparable (different snapshot).
- Third-party repos report only local metrics; Makkkelyie's Kaggle score 27.72 is far below ours and is no evidence for transfer.
- Lead-only knowledge: our 10k train/hidden divergence is the main reproducibility red flag for the paper's 10k claim.

## Integration and Setup Risks

- GLOMAP: needs only a code change in the mapper stage (pycolmap 4.2.1 already installed). Risks: intrinsics from view-graph calibration vs our per-image SIMPLE_RADIAL; look-alike pairs corrupting rotation averaging; exact Python entry point name unconfirmed ("global mapping bindings", 4.0.0 changelog) [C206]. A CPU-only Kaggle kernel could pilot it.
- FlexGlue upstream fixes after v0.1 (#16 distance threshold frame, #18 never exit after layer 1, both Nov 2026): check whether our Kaggle dataset snapshot predates them [C201]. Cheap and potentially relevant since the covisibility gate depends on early-exit behaviour.
- RaCo detector is loaded from main by FlexGlue (commit 7b0b5f3) and scored 66.6 vs DaD 65.7 at 4k in the paper table [C204]; licence of RaCo weights not checked.
- LightGlue ensembles (ALIKED, DISK) need extra weights offline; LightGlue repo has no releases (weights downloaded from GitHub release URLs at runtime, must be packaged as a dataset). Not verified in this session.

## Licensing Constraints

- SuperPoint: NC (exclude), appears in most third-party recipes (yangyefd, 2nd place). 
- ALIKED BSD-3, DISK Apache-2.0, LightGlue Apache-2.0, DaD/RoMaV2/LoMa/FlexGlue MIT code. Ambiguities to flag: DaD weights licence unstated; LoMa weights licence not explicit; RaCo untested; RoMaV2 weights licence unstated; Makkkelyie repo has no visible licence; DINOv3 inside FlexGlue and RoMaV2 (accepted as status quo by the user).
- MASt3R (1st/5th place) excluded as per user decision.

## RQ-08 (matcher ensembles): what the evidence says

- No source I found quantifies an ALIKED+LightGlue or DISK+LightGlue ensemble on IMC2025 ongoing. The FlexGlue paper shows FlexGlue (4k) above LoMa-B (LightGlue-class) by 4.7 points private (61.74 vs 57.01) [C203], so a LightGlue-class second matcher is unlikely to beat FlexGlue alone; any gain would come from union of matches (diversity) and is untested.
- Detector choice at 4k changes IMC2025 score by <=0.9 (SuperPoint 66.6, DaD 65.7, RaCo 66.6) [C204], so a detector swap is not a large lever; keypoint count is (per paper, +8.4 at 10k).
- RoMa v2 standalone dense matching: no T4 cost data found [C211]. FlexGlue already embeds the RoMa v2 refiner.
- 3rd-place style multi-view (quadrants + half-res, 25 combos) and rotation retries are the licence-compatible untried tricks in the original comp [C208]; FlexGlue is a ~linear-scaling matcher so crops are feasible, but no ablation numbers exist.

## Coverage and Limitations

- Searched: GitHub pages (FlexGlue main, commits, issues, #19; colmap releases; glomap; RoMaV2; LightGlue; DaD; LoMa; two third-party IMC repos), PyPI pycolmap, COLMAP changelog (first 100k of 236k chars only, so entries after 4.2.1 and 4.0.0 details past the cut-off unread), arXiv FlexGlue HTML (first 100k of 109k chars, read via summarizer), Zenn roundup, docswell slides, web searches ("IMC 2025 top solution writeup", "image-matching-challenge-2025-ongoing notebook FlexGlue DaD", "pycolmap global_mapper wheel", "kaggle ongoing discussion 77 FlexGlue").
- NOT accessible: any Kaggle page (discussion, notebooks, writeups, recap blog return only the title to WebFetch); speakerdeck (DNS error); GitHub MCP (401). Hence RQ-01 on the ongoing board (what 77.90 and 77.16 do) is unanswered; nothing public found. FlexGlue GitHub commit dates for LightGlue/RoMaV2/DaD/LoMa were not shown by the fetch tool. The paper PDF could not be rendered (no pdftoppm); the saved copy is at C:\Users\yesau\.claude\projects\D--CV-Project\93b82d3e-3c6a-494d-8237-792abd7ecb12\tool-results\webfetch-1796508552539-9x9xwn.pdf if the lead can read it.
- No quantified IMC2025 ablations from top-10 writeups were obtained; the speakerdeck 10th-place and Kaggle 1st-place writeups were not read. No Kaggle-installable pycolmap wheel was verified; the wheel we already use (4.2.1) includes the global mapper per the changelog.
- Fetch-model summaries may contain errors; claims are marked unverified or partially_verified accordingly.

## Open Questions

1. Which detector and mapper produced the paper's 10k row (ongoing 74.07), and does the table caption say? Read Table 5 and Section 4.5 directly.
2. Does our pinned FlexGlue copy include commits #16 (2026-11-03) and #18 (2026-11-10)?
3. What does the 77-point entries' discussion or notebook say? Needs a logged-in read of Kaggle's ongoing discussion tab.
4. Does pycolmap 4.2.1 expose the global mapper as `pycolmap.global_mapping(...)`, and does it handle our multi-scene folders? (CPU-kernel pilot.)
5. Weight licences of DaD, RaCo, RoMaV2, LoMa.

## Messages

None (subagent mode).
