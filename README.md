# IMC 2025 Ongoing: FlexGlue + COLMAP pipeline

University computer-vision project. Goal: maximise the leaderboard score on Kaggle's
[Image Matching Challenge 2025 Ongoing](https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing)
(code competition: the submitted notebook runs offline on Kaggle, T4 x2). Team: Yesaullah, Murtaza.
The course also asks for a reproduced top-10 solution plus our own model; the Kaggle score comes first.

## Setup (Windows, Python 3.13)
Run from the project root. The project uses a virtual environment in `.venv/`.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --timeout 120 --retries 10 -r requirements-local.txt
    kaggle --version        # CLI 2.2.5, signed in; never print or commit credential files

Calling `.venv\Scripts\python.exe` directly needs no activation. The Kaggle CLI is not in
`requirements-local.txt`; it is the copy installed in the global Python 3.13, found through `PATH`.

## Tests
    .\.venv\Scripts\python.exe -m pytest

Every `python` command in this project (e.g. `scripts/score.py`, `python -m imc.inventory`) should use
the `.venv` interpreter.

## Layout
`imc/` package · `configs/` YAML · `notebooks/` Kaggle notebook sources · `scripts/` local tools ·
`tests/` pytest · `docs/` per-module notes · `data/` competition data (PRIVATE to the team, rule 4b; do not upload) ·
`tools/imc25_utils/` official scorer. Not a git repository.

## Module workflow
One module per session, listed in `MODULES.md` with acceptance checks. At the end of a module, write
`docs/<module>.md` and update the status column. Nothing runs on Kaggle (push, upload, submit) without approval.

## Plan files
`PLAN.md` (revision 4, the source of truth; section 7A is the score-first protocol), `MODULES.md`.
`PLAN_rev2_backup.md`, `PLAN_rev3_backup.md` and `PLAN_review_GPT-6.md` are history only.
