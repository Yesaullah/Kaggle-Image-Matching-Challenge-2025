# Evidence verifier report (RQ-13, Phase 6)

Fragment: `work/evidence-verifier-evidence.json` (36 full claim objects, 1 new source S700). Notes are in both `verification_note` and appended to `uncertainty`. Sources were re-opened by me: arXiv 2610.32976v1 and 2611.39121v1 (keyword passages), HF model cards and COLMAP changelog (via fetch summariser), Zenn article, local files, installed pycolmap 4.2.1, Kaggle CLI.

## Audit Table

| Claim | Checked against | Result | Status | Note |
|---|---|---|---|---|
| C100 | FlexGlue Table 5 (S100) | all 15 numbers exact; 10k detector unstated | verified_primary | section 6.1 in HTML = Sec. 4.5 numbering |
| C101 | FlexGlue text search | 'mapper' 0 hits holds | verified_primary | HTML text only |
| C103 | Keystone Table 1, Sec. 7 | numbers, setting, hardware exact | verified_primary | |
| C104 | Keystone Tables 1, 3, 4 | numbers exact, framing overreaches | partially_verified | GLOMAP beats COLMAP on all thresholds of IMC2021 5- and 10-image bags; omitted: ETH3D SLAM abs recall slightly higher, Aachen DB 56.4 vs 29.0 |
| C106 | Keystone Sec. 9.1 | quote verbatim; Fig. 1 datasets unconfirmed | partially_verified | "nearly COLMAP accuracy" is paper's "nearly the same accuracy whether FF, hybrid or SfM start" |
| C108 | HF cards x3 (summariser) | Apache-2.0, 0.12B, 1B, vggt-aup-license, gated | verified_primary | licence text not read |
| C203 | FlexGlue Table 5 | exact | verified_primary | dangling S207 repointed to S100 |
| C206 | COLMAP changelog (first 100k chars) | main version entries confirmed; details not | partially_verified | multiple_models default, pycolmap exposure, view-graph calibration unconfirmed |
| C208 | Zenn article S208 | ranks 1,3,4(classifier+NetVLAD),5,6,8,10 confirmed; 2nd ALIKED/SIFT/crops, 3rd rotation retries not in S208 | unverifiable | secondary source; S209 not re-read |
| C214 | Kaggle pages | inaccessible, snippets only | unverifiable | |
| C300 | run_report.json | exact | verified_primary | |
| C302 | scores.csv vs audit.md | exact; sum +19.12 (+0.10 from skipped PT) = +1.48 | verified_primary | |
| C303 | run_report.json, scores.csv | exact (-8.82, -0.68) | verified_primary | |
| C304 | table.md | exact | verified_primary | |
| C305 | recomputed | sum -6.86 / mean -0.53 vs claimed -6.81/-0.52; components check | partially_verified | estimate, basis accurate |
| C307 | runner.py:508, colmap_bridge.py, safe_csv.py | quote verbatim; 'partial' status exists | verified_primary | replace_folder also does dataset and file validation |
| C311 | audit.md mean row | exact | verified_primary | |
| C312 | HANDOVER lines 21, 84, 88, 102; table.md | exact; exhaustive now confirmed | verified_primary | |
| C317 | recomputation | arithmetic ok; 'tested' alternatives overstated | partially_verified | hypothesis |
| C500 | HANDOVER lines 75, 100 | message and queue exact; v1 cancel only planned | verified_primary | |
| C501 | docs/M9.md line 68 | verbatim | verified_primary | |
| C502 | docs/M8.md:57, run_report.json | exact | verified_primary | |
| C503 | HANDOVER 58, table.md | exact | verified_primary | sd 0.34 is sd of 3 seed means, not 'over 13 folders' |
| C504 | table.md | exact | verified_primary | |
| C505 | docs/M3.md:33, HANDOVER 58, 84 | numbers as written; '3.6 GPU-h' is wall time (13,013 s) | partially_verified | physical GPU-h about 7.2 on 2 T4 |
| C508 | HANDOVER, Kaggle CLI | exact | verified_primary | |
| C511 | inputs C500/C502/C501 | inputs ok; estimate unmeasured | partially_verified | 5.3 h is train save run |
| C400 | HANDOVER, m14_quick.py:159, m8.is_rerun | code behaviour confirmed; scored-file inference not | partially_verified | dangling S400 repointed to S500 + S700 |
| C403 | none | no basis source | unverifiable | estimate |
| C407 | FlexGlue text | premise ok; 0.9 is ETH3D-only | partially_verified | hypothesis |
| C408 | HANDOVER | one hidden M8 observation only | partially_verified | hypothesis |
| C003 | pycolmap 4.2.1 in build/m3venv | signature, docstring, symbols exact | verified_primary | Kaggle Linux wheel unchecked |
| C004 | FlexGlue text | quote verbatim | verified_primary | dangling S004 repointed to S100 |
| C005 | Kaggle CLI 2026-12-06 | exact | verified_primary | |
| C006 | m11_arms_a_results.json | oracle 74.14, avg 73.54, selectors 73.36/73.43 exact; identical counts in 9 not 10 of 13 | partially_verified | conclusion unchanged |
| C308 | docs/M8.md:57 | verbatim | verified_primary | medium impact, included on request |

## Contradictions Found (ordered by effect on conclusions)

1. **C104 (overreach, changes a conclusion).** Keystone's own tables show GLOMAP at or above COLMAP on small internet-photo bags (IMC2021 5 and 10 images, all thresholds), on ETH3D SLAM abs recall and on Aachen DB (56.4 vs 29.0). It is below COLMAP on ETH3D, the 25-image bag, SMERF and Aachen sequences. So the evidence does not support "a global mapper is unlikely to improve accuracy" for IMC-like folders. It supports "mixed, worse on larger and denser sets". A cheap CPU global-mapper arm is not ruled out by C104. Note C206/C003 confirm pycolmap 4.2.1 has `global_mapping`.
2. **C006 minor.** 9 of 13 (not 10) folders have identical registered counts. The "counts carry little signal" conclusion is unchanged.
3. **C505 minor.** "3.6 GPU-h" for 640 px matching is wall-hours on two T4s, so physical GPU-h is about 7.2. This matters for the quota arithmetic (RQ-11).
4. **C317 overstated.** Contention and time-out are listed as "tested" but were not. Treat the -4.3 residual as an unexplained hypothesis.
5. **C208** details (2nd-place ALIKED/SIFT/crops, 3rd-place rotation retries) are not supported by S208 (the article says rotation is not described for any team). They may come from S209 (not re-read). Do not use them as findings.
6. **Dangling source IDs.** S207 (C203), S004 (C004), S400 (C400) are not defined in `evidence.json`. I repointed them (C203 and C004 to S100, C400 to S500 and new S700). Medium and low claims C201/C202 cite S201/S202 that are also undefined (out of audit scope, lead should fix). The validator does not flag any of these.

No claim is `contradicted`: every number I could check reproduced.

## Unverifiable Claims

- C214 (Kaggle pages inaccessible, snippets only).
- C208 (secondary blog; primary writeups unreachable).
- C403 (pure estimate with no basis source).

## Validator Output

`rc.py validate --slug imc-next-gains` (run on the master, my fragment not yet merged): 83 errors, 24 warnings. Evidence-related only:
- Errors: C203, C208, C317, C511, C400, C403, C407, C408 are still `unverified` (should clear after merging this fragment).
- Errors: performance claims C401, C402, C403, C404 lack `performance_context` (solution-architect's claims; not fixed by me).
- Warnings: 23 high-impact claims lack `audited_by` (clear after merge). Claims C006, C204, C300, C301, C320, C400-C409 etc. are never cited in the dossier.
- All other errors are deliverable placeholders (files 02, 05-11), expected at this stage.
- Note C214 will become `unverifiable` and C208 `unverifiable` after merge; the finalize rule only forbids `unverified` for high impact.

## Coverage

35 of 35 `impact: high` claims audited (plus C308 medium). Result for the 35 high-impact claims: 21 verified_primary, 11 partially_verified, 3 unverifiable, 0 contradicted (C308 adds one more verified_primary). Opinion items: C305, C317, C403, C407, C408, C511 checked on basis only. Limitations: HF cards and COLMAP changelog were read through a fetch summariser (changelog only first 100k of 237k chars); Keystone Fig. 1 and FlexGlue supplementary not read; the HF VGGT licence text not read; pycolmap nested option attributes not enumerated.
