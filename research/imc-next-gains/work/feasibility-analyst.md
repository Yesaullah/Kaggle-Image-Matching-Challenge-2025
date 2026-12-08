# Feasibility analysis (RQ-11)

Labels: **obs** = observed in a project file (cited); **est** = my estimate with basis. Evidence IDs C500-C517.
Brief limits used: hidden-score objective, 1-2 weeks from 2026-12-06, T4x2, 9 h, offline, 5 submissions/day, about 30 GPU-h/week for experiments, CPU kernels cost no GPU quota, two students, non-commercial weights excluded.

## Constraint Check

| Candidate | Time (1-2 wk) | Kaggle 9 h / guard | GPU quota | Licence / offline | Verdict |
|---|---|---|---|---|---|
| 1 Hidden A/B via quick-save | at risk: queue and rerun time limit arms to about 6-15 | ok per arm (3-5.3 h) | at risk: rerun charge unverified (C501) | ok | **feasible, conditional** |
| 2 Retriangulation + global BA | ok | ok (minutes, est) | none (CPU) | ok (pycolmap 4.2.1 in use) | feasible, low expected gain |
| 3 Multi-seed / global_mapping | ok | ok for 3-4 seeds at 4k (est) | none | ok; global_mapping untested | feasible (seeds), conditional (global_mapping) |
| 4 Paper-faithful 10k single pass | ok | ok about 4.7-5.1 h (est) | about 2-3 GPU-session-h pilot | ok | feasible but already contradicted on hidden |
| 5 Crops / 90 degree retries | ok | ok | about 0.04-0.07 session-h per 1,000 calls | ok | conditional (yield unknown) |
| 6 DA3-BASE / MapAnything-Apache rescue | at risk: 4-8 person-days, no timing data | unknown | GPU pilot needed | Apache variants only; wheels risk | conditional / likely infeasible for a score gain in 1-2 wk |
| 7 Covisibility 0.9 / RaCo | gate ok; RaCo at risk | ok | gate none; RaCo about 2 GPU-h | RaCo licence not checked | gate feasible, RaCo conditional |

Constraint conflicts classification: none is a **blocker**. **Major**: (a) hidden-board arm count limited by queue and 2-session cap (C500); (b) hidden vs train divergence: 10k went +1.48 train to -4.81 hidden (C508), so train-only pilots cannot validate matching changes. **Minor**: rerun quota charge unverified (C501); RaCo licence unchecked.

## Data Availability

- No new datasets needed for items 1-5 and 7. The 13 train folders (1,945 images) plus cached 4k matches (obs: HANDOVER.md lines 12-24, 58) are the CPU pilot bed. The hidden test (~1,300 images, folder sizes unknown) is accessible only through the rerun.
- Item 6 needs a small subset of unregistered images, which can be taken from M8 outputs (audit counterfactual "fill unregistered" +3.69 oracle, C507). Weights are public (Apache variants, C509, C510), not downloaded.

## Compute and Cost Estimates

| Item | Basis | Estimate (range) | Pilot | Deployment |
|---|---|---|---|---|
| 1 A/B arm | obs M8 rerun about 3 h (docs/M8.md:57); m11_run save run 5.3 h (run_report.json) | 3 h (4k), 5-5.5 h (10k) wall per arm; 6-15 arms in 10 days, not 50 | n/a | n/a |
| 1 noise | obs seed means 73.32/73.93/73.36 (C503) | sd about 0.34 of a 13-folder mean; difference of two runs about 0.5 sd; resolving less than 1 point on train scale needs repeats; hidden noise unknown, likely larger | | |
| 1 quota | docs/M9.md:68 unverified | unknown. Measure: run `kaggle quota` before and after one rerun (docs/M2.md:67 wrapper) | | |
| 2 BA | est: 5-25 percent of obs 2.0 s/image | 0.1-0.5 s/image; 2-11 min per 1,300 images | 1 CPU kernel, about 1.5 h on train | adds under 15 min |
| 3 seeds | obs 2.0 s/image at 4k (3,100-3,200 s per 1,300); slack about 15,800 s | 3-4 extra seeds fit; each +3,100 s | CPU kernel: 3 seeds x 4,700 s = about 4 h, 0 quota | +9,000-12,000 s |
| 3 global_mapping | no basis found | unknown | needs 1 CPU test | |
| 4 10k single pass | obs 6.73 pairs/s, 7.28 s/image | about 17,000-18,500 s (4.7-5.1 h) | already done as m11_run: hidden 63.23 | 5.3 h obs |
| 5 retries | obs 4.2-7.7 pairs/s | 130-240 s per 1,000 calls = 0.04-0.07 session-h (0.07-0.13 physical GPU-h); 10.8k calls about 0.4-0.7 h | about 1-2 h GPU on train | +0.4-0.7 h |
| 6 FF models | param counts; no T4 numbers found | DA3-BASE about 0.25 GB fp16; MapAnything about 2 GB fp16 weights; activations unknown | about 2-4 GPU-h to measure | unknown |
| 7 gate 0.9 | obs 2.0 s/image | about 4,700 s CPU per seed on train; 0 GPU | CPU | no extra cost (fewer pairs, faster mapper) |
| 7 RaCo | matching 54k pairs at 6.7-7.4/s | about 2-2.3 session-h plus extraction | GPU | needs licence check |

## Effort and Maintenance (person-days, est)

1. Hidden A/B: 0.5-1 d (quick-save exists, m14_quick). Ops burden high: queue babysitting, approvals per push/submit.
2. BA post-pass: 1-2 d (pycolmap API use, safe fallback, tests).
3. Multi-seed with selection: 2-3 d; selection rule without GT is the risk (per-folder seed swing 3-4 points on amy/vineyard, so a proxy such as registered count or mean reprojection error could capture part of it; unproven). global_mapping +1-2 d.
4. 10k single pass: 0.5 d (config already exists), but evidence says do not.
5. Retries: 2-3 d (rotation handling, keypoint rotation, merging matches).
6. Feed-forward rescue: 4-8 d (wheel packaging, alignment to COLMAP frame via Sim3, fp16 checks, group selection). Highest maintenance and offline risk.
7. Gate: 0.5 d; RaCo: 3-5 d.

## Blockers

None meet the "blocker" bar. Candidate critical issues for the lead:
- **Hidden-board throughput** (major): queued runs have stalled (HANDOVER.md:75, 100), 2-session cap; arms must be chosen and ordered before day 1; every push needs approval.
- **Train-hidden decoupling** (major): any option that only passes on train has unknown hidden value; the cheap, quota-free pilots (2, 3, 7-gate) are mapper-side CPU changes, which should transfer better than matching-side changes, but this is a hypothesis.

## Open Questions

1. Does a scoring rerun draw on weekly GPU quota? Measure with the quota command around one rerun.
2. Rerun queue time distribution (only anecdotes: v1 stuck, m14_quick v1 cancelled).
3. Hidden folder sizes: one very large folder would break mapper time per folder (superlinear) and the 10k path.
4. Does the quick-save variant's folder choice change the mapper seed or code path versus the full rerun (verify equal CSV semantics before trusting an arm)?
5. RaCo licence and weights; T4 numbers for DA3-BASE/MapAnything: not found in searched sources (WebSearch snippets only; model cards not opened).
6. Effect of a larger-than-1 point difference being detectable: sd of hidden score unknown; propose duplicating one baseline arm on hidden to estimate noise (cost about 3 h wall).

## Verdicts

1 conditional-feasible (plan about 6-10 arms, include a repeated baseline); 2 feasible, low value; 3 feasible (seeds), best CPU-only lever; 4 feasible but already refuted; 5 conditional; 6 conditional/likely not worth it in 1-2 weeks; 7 gate feasible, RaCo conditional.

## Messages

None sent. Not verified: all est numbers above; only the C500-C508 items are observed.
