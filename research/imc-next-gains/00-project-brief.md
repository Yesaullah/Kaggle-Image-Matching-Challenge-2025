# Project Brief

## Problem Statement

A two-student team (course project, FAST) competes on Kaggle "Image Matching Challenge 2025 Ongoing" (IMC25-ongoing). Each hidden test folder mixes one or more look-alike scenes plus outliers; the notebook must output, per image, a scene cluster label and a camera pose. Score = mean over folders of the harmonic mean of mAA (camera-centre accuracy after similarity alignment, scene-specific thresholds) and a clustering score. Course grading is relative to the Kaggle score, so the objective is the highest hidden-leaderboard score reachable in the remaining 1–2 weeks.

Current state (observed, 2026-12-06, Kaggle API): our best public score is **68.04** (M8: DaD 4,096 keypoints at 1,024 px, FlexGlue v0.1 matcher with 512×512 descriptor input, FlexGlue-GeM retrieval, covisibility gate 0.7, COLMAP/pycolmap 4.2.1 incremental multi-model mapper, SIMPLE_RADIAL per image, 4 px verification; offline train mean 73.74). Leaderboard: 77.90 (Philipp Lindenberger, FlexGlue first author), 77.16 (ワンジェ), 70.42 (k230023, classmate), **68.04 us (4th)**, 67.70, 66.14 (classmates). A 10k keypoint upgrade scored **+1.48 on train but 63.23 on hidden (−4.81)**; a strict-swap variant (M14) is pending. Previously rejected on train: calibration changes (shared camera −15, SIMPLE_PINHOLE −2.45, 2 px verify ≈ 0), 640 px descriptors (−0.30), exhaustive pairs (≈ 0), graph/track scene splitting (not generic). The 1 Dec research note (`docs/IMC2025-research.md`) lists nine incremental strategies; this run must re-examine them in light of those results and look for genuinely new directions with a real chance of significant gains.

## Requirements

- R-01: Recommend directions ranked by expected hidden-leaderboard gain, with honest uncertainty; only directions with a real chance of a significant gain (target: ≥ +2 points hidden; reaching 3rd needs +2.4, 2nd needs +9.1).
- R-02: Cover both improvements to the existing FlexGlue+COLMAP pipeline and new solution directions (different mapper, matcher ensembles, feed-forward 3D models, learned components).
- R-03: Explain, as far as evidence allows, why train gains failed to transfer to hidden (10k: +1.48 train → −4.81 hidden), since every recommendation depends on that.
- R-04: Every option must run inside Kaggle limits: notebook-only, internet off, ≤ 9 h, 2× T4 (16 GB, no bf16), offline weights packaged as Kaggle datasets/models, ~1,300 hidden images of unknown folder structure.
- R-05: Each option needs a cheap, distinguishing pilot experiment and a stop rule.
- R-06: Deliver a clear findings file in the project directory.

## Constraints

Hard limits:
- Kaggle code-competition rules: internet off, ≤ 9 h run, T4×2, 5 submissions/day/team.
- **Licence (user decision 2026-12-06): exclude non-commercial weights/code** (MASt3R/DUSt3R, VGGT-1B non-commercial and VGGT-Ω, SuperPoint, π³X weights, Doppelgangers++). Mixed-licence items already in use (FlexGlue's DINOv3 backbone) stay as the status quo.
- Deadline: **1–2 weeks** from 2026-12-06 (user answer).
- Every Kaggle push and submission needs explicit user approval.
Soft preferences: keep usage moderate; local machine has no NVIDIA GPU and limited memory, so heavy work runs as Kaggle kernels.

## Objectives

- Intended outcome: working competition system (development orientation) — maximise the hidden Kaggle score.
- Priorities (from standing project memory): 1) leaderboard score, 2) finishing within 1–2 weeks, 3) a defensible "own model" contribution for the CVPR-style course report (secondary).
- Ambition: substantial — user asked for directions with "significant returns", not marginal tuning.
- Measurable success: a submission beating 68.04 by ≥ 2.4 (3rd place) with a credible path toward the 77-point tier.

## Novelty Expectations

Incremental. Academic novelty is not required for the score; the course rewards "the highest-performing novel model", so a method with an identifiable original component is a tie-breaker, not a gate.

## Budget and Compute

- Development/experiments: Kaggle notebooks, two team accounts; **about half the combined weekly GPU quota (~30 GPU-h/week)** may go to experiments, the rest is kept for submissions (user answer). CPU-only Kaggle kernels cost no GPU quota and have been used for mapper arms.
- Deployment: the same Kaggle T4×2 notebook, ≤ 9 h, offline.
- Local: Windows, Python 3.13, no NVIDIA GPU — code writing and small CPU checks only.
- Monetary/API budget: none stated (unknown); no paid services assumed.

## Mode Selection

Deep, chosen by the user (complexity score would be 4: CV + systems/benchmark transfer, fast-moving field, high cost of a wrong decision with a 1–2 week window, needs literature and feasibility depth). Deep-mode agent-team gate is CLOSED, so the deep role set runs as ordinary subagents (Sonnet) with lead-mediated cross-examination.

## Assumptions

- (assumption) The hidden test has ~1,300 images in folders of unknown names/sizes; the 13 train folders are not the hidden folders (stated on the competition data page, per project docs/M1.md).
- (assumption) The ongoing leaderboard is a single combined public+private split (organizer discussion, per 1 Dec note).
- (assumption) Kaggle GPU quota is ~30 h/week/account; a hidden rerun's quota charge is unverified.
- (assumption) The M14 pending score will not change the overall direction by more than ±5 points; recommendations are conditional on it.

## Out of Scope

Implementation; pushing or submitting anything; the NVS-NAR-IQA bonus; the LaTeX report itself; any non-commercial-weight route (excluded by the user).
