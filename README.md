# Image Matching Challenge 2025: FlexGlue + COLMAP with track-graph scene splitting

Course project for **Computer Vision** (BS Artificial Intelligence), FAST National University of Computer and Emerging
Sciences.

**Team:** Yesaullah Sheikh (23K-0019), Murtaza Jafri (23K-0076), Emaan Arshad (23I-2560)

**Report:** [`report/Project Report.pdf`](report/Project%20Report.pdf) (CVPR format)

## The task

[Image Matching Challenge 2025](https://www.kaggle.com/competitions/image-matching-challenge-2025) is a Kaggle code
competition held with the CVPR 2025 Image Matching Workshop. Each test folder mixes photos of several scenes that look alike,
plus outlier photos. For every photo, a submission gives a scene label (or `outliers`) and a camera pose. The score per
folder is the harmonic mean of pose accuracy (mAA) and cluster purity, averaged over folders. The submitted notebook runs
offline on Kaggle's hidden test set (two T4 GPUs, 9 hours). We competed on the
[ongoing leaderboard](https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing).

## Results (public leaderboard, ongoing competition)

| Entry | Score |
|---|---|
| 2025 winner, MASt3R + COLMAP (original 2025 public board) | 52.64 |
| FlexGlue paper, 4,096 keypoints (reported by its authors) | 65.65 |
| Our FlexGlue + COLMAP pipeline | 68.04 |
| + track-graph scene split | 70.42 |
| + folder-level keypoint cap | 70.43 |
| Same configuration, mapper seed 1 (best entry) | **71.69** |

Changes we tested and rejected, such as 10,000 keypoints per image (63.23) and a looser split threshold (67.52), are
described in the report.

## Method

1. **Keypoints and descriptors:** DaD keypoints (4,096 per image, detected at 1,024 px), FlexGlue descriptors at 512 px.
2. **Pair selection:** a k-nearest-neighbour graph over global descriptors, with k chosen to fit the matching time budget.
3. **Matching:** FlexGlue on two GPUs; pairs with a covisibility score below 0.7 are dropped.
4. **Mapping:** pycolmap geometric verification and the incremental mapper with multiple models; each model is one scene,
   unregistered photos are outliers.
5. **Track-graph scene split (ours):** each model's photos are linked by the 3D points they share, the graph is split by
   spectral clustering, and a split is kept only when every group has at least 12 photos and shares almost none of its
   links with the other groups (escape fraction at most 0.015). Poses are unchanged.
6. **Folder-level keypoint cap (ours):** in folders made mostly of small, upsampled images, only matches between each
   image's best keypoints are kept, with the budget scaled by image area. This stops false links between look-alike scenes.

We also rebuilt the 2025 winner's notebook for the current Kaggle environment (`scripts/build_m9_ns64.py`, `docs/M9.md`);
its save run completes. It was not submitted because its MASt3R and SuperPoint licences are non-commercial, which conflicts
with competition rule 6c.

## Repository layout

| Path | Contents |
|---|---|
| `imc/` | the pipeline package (features, pairs, matching, COLMAP bridge, scene split, runner, metric wrappers) |
| `configs/default.yaml` | pipeline configuration |
| `scripts/` | builders that generate the Kaggle notebooks, plus local tools |
| `notebooks/` | generated Kaggle notebooks (best entry: `m20_seed1.py`) |
| `tests/` | pytest suite |
| `tools/imc25_utils/` | official competition metric |
| `docs/`, `research/` | module notes and research notes |
| `PLAN.md`, `MODULES.md` | project plan and module list |
| `report/` | the report PDF |

The competition data is not included (competition rules). Download it from the
[competition page](https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing/data) into `data/`.

## Setup and tests (Windows, Python 3.13)

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --timeout 120 --retries 10 -r requirements-local.txt
    .\.venv\Scripts\python.exe -m pytest

The Kaggle notebooks are built locally, for example `python scripts/build_m8_run.py --split --small-topk --out notebooks/<name>.py`,
and run on Kaggle with the Kaggle CLI. Never commit Kaggle credentials.

## Acknowledgements

FlexGlue (Lindenberger, Sarlin, Miksik et al.; code MIT, weights include a DINOv3 backbone under Meta's DINOv3 licence),
DaD (Edstedt et al.), COLMAP and pycolmap (BSD), and the IMC 2025 organisers and their official metric.
