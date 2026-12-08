# Literature researcher: RQ-02, RQ-03, RQ-04

Run date 2026-12-06. Evidence IDs S100-S107, C100-C111 (see literature-researcher-evidence.json). About 29 tool calls used; coverage is partial (see end).

## Queries Run
- arXiv get_abstract 2610.32976 (FlexGlue): 1 result. Full text downloaded; search_paper_text keywords: "IMC" (9 passages), "COLMAP" (3), "Kaggle" (5), "retriev" (5), "covisibility threshold" (1), "mapper" (0), "10k" (4).
- Semantic Scholar search_papers x3 (global SfM / DA3 / VGGT+BA): all rate-limited, 0 results. Not retried.
- arXiv search "global structure-from-motion GPU accelerated GLOMAP faster accurate" (2025-06+): 8 results, mostly irrelevant (cuSfM 2510.15271 only).
- arXiv search "feed-forward reconstruction VGGT Depth Anything 3 MapAnything bundle adjustment hybrid SfM benchmark" (2025-11+): 10 results; key: Keystone 2611.39121, LoopVGGT 2611.38227, InitFree-SfM 2611.31516.
- arXiv search 'global SfM rotation averaging ... outperforms incremental COLMAP' (cs.CV, 2025-03+): 10 results; key: GLUEMAP 2605.26103, Glob3R 2607.09225, DGSfM 2607.09507, HETA++ 2607.15912, view-graph-pruning 2608.22054.
- arXiv search "Image Matching Challenge 2025 solution winners MASt3R GLOMAP VGGT lessons": 6 results, none relevant (no IMC2025 winner write-up on arXiv found). Second IMC2025 query: 6 results, only a LeJEPA-based scene-discovery paper (2602.07016), not read.
- arXiv search for DA3 title: found 2511.10647 (abstract read).
- Full-text reads (search_paper_text): Keystone ("AUC", "time", "triangulation"), GLUEMAP ("AUC", "runtime").
- WebFetch: HF cards DA3-BASE, map-anything-apache, VGGT-1B-Commercial; Keystone project page.

## Key Findings

### RQ-02: what FlexGlue did for 74.07
- Table 5 of the paper gives IMC2025 hidden-set scores. Rows: FlexGlue no filter 61.23 ongoing; with filter 65.65; 10k keypoints with filter 74.07 (private 74.62, public 73.78) [C100]. The 4k with-filter row is 8.4 points below the 10k row; our 4k run (68.04) is above their 4k, but our 10k run (63.23) is far below their 10k [C100]. The gap is therefore at 10k only.
- The paper text does NOT describe the IMC pipeline: no mapper, pair-selection, resolution or post-processing details; the only phrase is "without extensive tuning" [C101]. The only hard settings are the ETH3D ones (COLMAP via hloc defaults, exhaustive pairs, 3 seeds, covisibility threshold 0.9) and the 4k Table 9 setup (detection at 1024 px, model input 512 px, sparse-to-sparse) [C101, C102]. Our covisibility gate 0.7 differs from 0.9 used in the paper's ETH3D runs; whether 0.9 was used on IMC is not stated.
- Detector choice matters little at 4k (SuperPoint 66.6, DaD 65.7, RaCo 66.6) [C102]; RaCo best on both ETH3D and IMC2025.
- Scene clustering in the paper's Fig. 10 comes from the retained-pair graph (visual disambiguation only) [C111].
- No FlexGlue v2 or follow-up found in the arXiv searches run. The github repo (cvg/flexglue) was not inspected (github MCP failed to connect); inspecting its README and any IMC example is the cheapest next step for RQ-02.
- Not-in-paper hypotheses (clearly speculation): 10k used sparse-to-dense mode or a higher model input; the mapper had longer time budget. Nothing retrieved supports either.

### RQ-03: back-ends and pose refinement
- Keystone (Nov 2026): training-free iterative triangulation + BA refinement of any initial cameras. On ETH3D it lifts COLMAP AUC@1 from 54.3 to 72.8; on IMC2021 internet photos the gains are only +1.1 to +2.3 AUC@3 and shrink as bags grow [C103]. Track handling and re-triangulation are the active ingredients; runs on CPU [C105]. No public code announced on the project page (S107). Direct relevance: it is the closest published match to "fix poses of already-registered images", but evidence on IMC-like data is modest and uses relative-pose AUC, not camera-centre mAA.
- GLOMAP-style global mappers: negative. In Keystone's own comparison GLOMAP is below COLMAP on ETH3D (recall 75.1 vs 89.0 at 5 cm) and on IMC2021 25-image bags and video data [C104]. GLUEMAP paper finds SIFT+GLOMAP best on full IMC2021 sets [C107]. This agrees with the IMC2025 winner's GLOMAP failure noted in the project docs (not re-verified here).
- GLUEMAP (Pan, Schonberger, Pollefeys; S102) is the strongest hybrid (global motion averaging + augmented BA) but relies on Doppelgangers++ (non-commercial) in its published pipeline and was not evaluated on multi-scene IMC2025 folders [C107].
- Not examined (titles only from search results; no evidence recorded): Glob3R 2607.09225, DGSfM 2607.09507, HETA++ 2607.15912, view-graph pruning 2608.22054, InitFree-SfM 2611.31516, InstantSfM, pixel-perfect/featuremetric refinement. No claim about their accuracy or licence is made.

### RQ-04: feed-forward models
- Licences: DA3-BASE Apache-2.0 (0.12B); MapAnything-Apache Apache-2.0 (~1B); VGGT-1B-Commercial under vggt-aup-license, commercial allowed except military, gated login [C108]. Redistribution of VGGT-Commercial as a Kaggle dataset not verified.
- Accuracy: feed-forward poses are clearly worse than feature-based SfM on ETH3D and IMC-like data; after Keystone refinement the spread between initialisers shrinks from 44 to 11 AUC@3 points [C106]. So a feed-forward model is not a better initialiser than our COLMAP model for registered images; the plausible role is a rescuer for unregistered images, which no source tests.
- Feed-forward models fail under view-graph radius and symmetry, collapsing multi-room scenes unless the pair graph is filtered [C110], consistent with the IMC2025 VGGT failures. DA3's headline pose claim (+44.3% over VGGT) was abstract-only and on its own benchmark [C109].

## Benchmarks and Protocols
- IMC2025 Kaggle score: harmonic mean of mAA and clustering; the FlexGlue numbers are on the hidden sets, comparable to our leaderboard score [C100].
- Keystone/GLUEMAP use relative-pose AUC (ETH3D @1/3/5 deg, IMC2021 @3/5/10 deg) and abs recall after Sim(3) alignment; these correlate with but are not the IMC25 camera-centre mAA. Not directly comparable to the Kaggle score.

## Negative / Critical Results
- GLOMAP below COLMAP on ETH3D, IMC2021 large bags, Aachen [C104]; SIFT+GLOMAP beats feed-forward hybrids on full IMC2021 [C107].
- Feed-forward models collapse multi-scene graphs [C110]; wrong poses cannot be repaired by refinement [C106].
- Keystone IMC2021 gains small [C103].

## Contradictions
- FlexGlue 10k gives +8.4 on the hidden set in the paper but gave -4.81 for us. Not resolved by the paper; no retrieved evidence explains it.
- Keystone claims GLOMAP and COLMAP converge after refinement, but GLOMAP stays below on video; the GLUEMAP paper ranks GLOMAP+SIFT best on large IMC2021 sets. Different matchers, so partly conflicting.

## Coverage and Limitations
- Semantic Scholar was rate-limited (3 failed queries); coverage relied on arXiv keyword search, which returned many irrelevant hits. The github MCP failed, so no repositories (flexglue, Keystone, GLOMAP/COLMAP 4.x global mapper, InstantSfM, MapAnything) were read.
- Not covered: COLMAP 4.x global_mapper release notes/licence, InstantSfM, pixel-perfect-sfm / featuremetric refinement, track-refinement papers other than Keystone, DA3 per-dataset pose tables, MapAnything accuracy tables, VGGT-Commercial full licence text, hybrids such as VGGT+BA beyond what Keystone/GLUEMAP report, and any IMC2025 top-solution write-ups (none found; project docs may hold them).
- Keystone and GLUEMAP were read through keyword passages, not top to bottom; Table 1 column parsing assumed the standard header order.
- Searches were English-only, arXiv through 2026-12-06.

## Open Questions
- What is the real 10k pipeline behind 74.07 (repo, notebook, mapper time budget, covisibility threshold)? Cheapest check: cvg/flexglue repo.
- Does a Keystone-style re-triangulation + global BA pass on our existing pycolmap models raise camera-centre mAA? Pilot is CPU-only: take the saved models from train folders (amy_gardens, ETs, PhotoTourism), run 5 rounds, compare mAA; stop if gain < +1 train point.
- Will a permissive feed-forward model register images COLMAP leaves unregistered (the +3.69 lever)? Untested in literature.

## Messages
None exchanged (subagent run).
