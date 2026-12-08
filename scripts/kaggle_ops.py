"""Wrappers around the `kaggle` CLI (2.2.5). Every subcommand accepts --dry-run (print the command; no side
effects, no files written).

push, upload-dataset and submit refuse to run without --yes (exit code 2): they run code on Kaggle, upload
data, or use one of the 5 daily submissions.

Exit codes: 0 ok, 1 failure, 2 refused or bad arguments, 3 `status --wait` timed out.

Examples (run with .venv\\Scripts\\python.exe)
  scripts/kaggle_ops.py push env_check --dry-run
  scripts/kaggle_ops.py status k230076murtazajafri/imc-env-check --wait
  scripts/kaggle_ops.py output k230076murtazajafri/imc-env-check
  scripts/kaggle_ops.py upload-dataset <folder> --slug imc-weights --title "IMC weights" --dry-run
  scripts/kaggle_ops.py quota
  scripts/kaggle_ops.py submit --kernel k230076murtazajafri/imc-run --version 3 -m "frozen FlexGlue" --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT / "notebooks"
BUILD_DIR = ROOT / "build"
DATA_DIR = ROOT / "data"
OWNER = os.environ.get("KAGGLE_OWNER", "k230076murtazajafri")  # Kaggle account that owns kernels/datasets (GPU account)
COMPETITION = "image-matching-challenge-2025-ongoing"
ACCELERATOR_T4X2 = "NvidiaTeslaT4"  # `kaggle kernels push --help`: 'NvidiaTeslaT4' = GPU T4 x2
SECRET_NAMES = {"kaggle.json", "access_token", "credentials.json", ".env"}
DATASET_META = "dataset-metadata.json"

# CLI 2.2.5 prints these and still exits 0, so the output has to be inspected.
FAILURE_MARKERS = ("push error", "creation error", "are not valid")
PUSH_OK = r"Kernel version (?:(\d+) )?successfully"
DATASET_OK = r"is being created"


class OpsError(Exception):
    """Bad input or an unsafe request; nothing was run."""


# ---------- metadata and command builders (pure) ----------

def kernel_metadata(name: str, code_file: str, owner: str = OWNER, gpu: bool = True, internet: bool = False,
                    datasets: list[str] | None = None, kernels: list[str] | None = None,
                    competition: bool = False) -> dict:
    """The kernel-metadata.json template. Slug is imc-<name>; the title must slugify to the same slug."""
    slug = f"imc-{name.lower().replace('_', '-')}"
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug.replace("-", " "),
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook" if code_file.endswith(".ipynb") else "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_tpu": False,
        "enable_internet": internet,  # the CLI defaults to True when this key is missing
        "dataset_sources": datasets or [],
        "competition_sources": [COMPETITION] if competition else [],
        "kernel_sources": kernels or [],
        "model_sources": [],
    }
    title_slug = re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-")
    if len(meta["title"]) < 5 or title_slug != slug:
        raise OpsError(f"title {meta['title']!r} must be at least 5 characters and slugify to {slug!r}")
    return meta


def check_dataset_metadata(meta: dict, creating: bool) -> None:
    """The local checks CLI 2.2.5 makes before uploading, so --dry-run fails where a real run would."""
    parts = str(meta.get("id", "")).split("/")
    if len(parts) != 2 or not all(parts):
        raise OpsError(f"dataset id must be owner/slug, got {meta.get('id')!r}")
    subtitle = meta.get("subtitle")
    if subtitle and not 20 <= len(subtitle) <= 80:
        raise OpsError("dataset subtitle must be 20-80 characters")
    if not creating:
        return
    if not 6 <= len(parts[1]) <= 50:
        raise OpsError(f"dataset slug must be 6-50 characters, got {parts[1]!r}")
    if not 6 <= len(meta.get("title", "")) <= 50:
        raise OpsError(f"dataset title must be 6-50 characters, got {meta.get('title')!r}")
    if len(meta.get("licenses") or []) != 1 or not meta["licenses"][0].get("name"):
        raise OpsError("dataset metadata needs exactly one license with a name")


def push_command(folder: Path, gpu: bool = True, timeout: int | None = None, no_run: bool = False) -> list[str]:
    cmd = ["kaggle", "kernels", "push", "-p", str(folder)]
    if gpu:
        cmd += ["--accelerator", ACCELERATOR_T4X2]
    if timeout:
        cmd += ["-t", str(timeout)]
    if no_run:
        cmd += ["--no-run"]
    return cmd


def dataset_command(folder: Path, version_notes: str | None = None) -> list[str]:
    # Private unless -u/--public is passed; this wrapper never passes it. -r zip: else subfolders are skipped.
    if version_notes:
        return ["kaggle", "datasets", "version", "-p", str(folder), "-m", version_notes, "-r", "zip"]
    return ["kaggle", "datasets", "create", "-p", str(folder), "-r", "zip"]


def submit_command(kernel: str, version: int, message: str, file_name: str = "submission.csv",
                   competition: str = COMPETITION) -> list[str]:
    return ["kaggle", "competitions", "submit", competition,
            "-k", kernel, "-v", str(version), "-f", file_name, "-m", message]


# ---------- running ----------

def execute(cmd: list[str]) -> tuple[int, str]:
    """Run the kaggle CLI, echoing stdout as it arrives; stderr (errors, progress bars) passes through."""
    exe = shutil.which(cmd[0])
    if exe is None:
        raise OpsError(f"{cmd[0]!r} not found on PATH")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}  # logs may not fit Windows cp1252
    lines = []
    with subprocess.Popen([exe, *cmd[1:]], stdout=subprocess.PIPE, text=True, encoding="utf-8",
                          errors="replace", env=env) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    return proc.returncode, "".join(lines)


def run(cmd: list[str], dry_run: bool, success: str | None = None) -> int:
    """Print and run one command. With `success`, also require that pattern and no failure marker."""
    if dry_run:
        print(f"[dry-run] {shlex.join(cmd)}")
        return 0
    print(f"$ {shlex.join(cmd)}", flush=True)
    code, out = execute(cmd)
    if code or success is None:
        return code
    failed = any(marker in out for marker in FAILURE_MARKERS)
    match = re.search(success, out)
    if match and match.groups() and match.group(1):
        print(f"kernel version: {match.group(1)} (pass to submit --version)")
    if failed or not match:
        note = " The version may still have been created; check Kaggle." if match else ""
        print(f"error: the kaggle CLI exited 0 but did not report clean success.{note}", file=sys.stderr)
        return 1
    return 0


# ---------- subcommands ----------

def find_source(name: str) -> Path:
    """notebooks/<name>.py or .ipynb (the extension may be given)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+(\.py|\.ipynb)?", name):
        raise OpsError(f"give a file name inside notebooks/ (letters, digits, _ and -), got {name!r}")
    names = [name] if "." in name else [f"{name}.ipynb", f"{name}.py"]
    found = [NOTEBOOKS_DIR / n for n in names if (NOTEBOOKS_DIR / n).is_file()]
    if len(found) != 1:
        raise OpsError(f"expected exactly one of {names} in {NOTEBOOKS_DIR}, found {len(found)}")
    return found[0]


def cmd_push(a: argparse.Namespace) -> int:
    src = find_source(a.name)
    meta = kernel_metadata(src.stem, src.name, owner=a.owner, gpu=not a.no_gpu, internet=a.internet,
                           datasets=a.dataset, kernels=a.kernel_source, competition=a.competition)
    folder = Path(a.build_dir).resolve() / "kernels" / src.stem
    text = json.dumps(meta, indent=2)
    print(f"{'would write' if a.dry_run else 'writing'} {folder / 'kernel-metadata.json'} and {src.name}:\n{text}")
    if not a.dry_run:
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, folder / src.name)
        (folder / "kernel-metadata.json").write_text(text, encoding="utf-8")
    return run(push_command(folder, not a.no_gpu, a.timeout, a.no_run), a.dry_run, success=PUSH_OK)


def cmd_status(a: argparse.Namespace) -> int:
    cmd = ["kaggle", "kernels", "status", a.kernel]
    if not a.wait or a.dry_run:
        return run(cmd, a.dry_run)
    deadline = time.monotonic() + a.max_wait
    errors = 0
    while True:
        code, out = execute(cmd)
        match = re.search(r'has status "([^"]+)"', out)
        if code or not match:
            errors += 1
            if errors >= 3:
                print("error: could not read the kernel status 3 times in a row", file=sys.stderr)
                return 1
        else:
            errors = 0
            # e.g. "KernelWorkerStatus.COMPLETE" or "complete"
            state = match.group(1).split(".")[-1].replace("_", "").lower()
            if state not in ("newscript", "queued", "running", "cancelrequested"):
                return 0 if state == "complete" else 1
        if time.monotonic() >= deadline:
            print("error: timed out waiting for the kernel", file=sys.stderr)
            return 3
        time.sleep(a.interval)


def cmd_logs(a: argparse.Namespace) -> int:
    return run(["kaggle", "kernels", "logs", a.kernel], a.dry_run)


def cmd_output(a: argparse.Namespace) -> int:
    path = Path(a.path) if a.path else BUILD_DIR / "output" / a.kernel.replace("/", "__")
    cmd = ["kaggle", "kernels", "output", a.kernel, "-p", str(path.resolve()), "-o"]
    if a.file_pattern:
        cmd += ["--file-pattern", a.file_pattern]
    return run(cmd, a.dry_run)


def cmd_upload_dataset(a: argparse.Namespace) -> int:
    folder = Path(a.folder).resolve()
    data = DATA_DIR.resolve()
    if not folder.is_dir():
        raise OpsError(f"not a folder: {folder}")
    if folder == data or data in folder.parents or folder in data.parents:
        raise OpsError(f"refusing {folder}: it is, holds or sits inside data/ (competition data stays private)")
    secrets = [p for p in folder.rglob("*") if p.name.lower() in SECRET_NAMES]
    if secrets:
        raise OpsError(f"refusing to upload possible credential files: {[str(p) for p in secrets]}")

    meta_path = folder / DATASET_META
    wanted_id = f"{a.owner}/{a.slug}" if a.slug else None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if wanted_id and meta.get("id") != wanted_id:
            raise OpsError(f"{meta_path} has id {meta.get('id')!r}, not {wanted_id!r}")
        if a.title and meta.get("title") != a.title:
            raise OpsError(f"{meta_path} has title {meta.get('title')!r}, not {a.title!r}")
        if not str(meta.get("id", "")).startswith(f"{a.owner}/"):
            raise OpsError(f"{meta_path} id {meta.get('id')!r} does not belong to {a.owner}")
        write_meta = False
    else:
        if not (a.slug and a.title):
            raise OpsError(f"{DATASET_META} is missing: pass --slug and --title")
        meta = {"title": a.title, "id": wanted_id, "licenses": [{"name": a.license}]}
        write_meta = True
    check_dataset_metadata(meta, creating=not a.version_notes)

    verb = ("would write" if a.dry_run else "writing") if write_meta else "using existing"
    text = json.dumps(meta, indent=2)
    print(f"{verb} {meta_path}:\n{text}\nfiles to upload (subfolders are zipped):")
    for p in sorted(folder.iterdir()):
        if p.name != DATASET_META:
            print(f"  {p.name}/" if p.is_dir() else f"  {p.name}  ({p.stat().st_size:,} bytes)")
    if a.version_notes:
        print("note: a new version keeps the dataset's current visibility.")
    if write_meta and not a.dry_run:
        meta_path.write_text(text, encoding="utf-8")
    return run(dataset_command(folder, a.version_notes), a.dry_run, success=DATASET_OK)


def cmd_quota(a: argparse.Namespace) -> int:
    first = run(["kaggle", "quota"], a.dry_run)
    second = run(["kaggle", "competitions", "submission-limits", a.competition], a.dry_run)
    return first or second


def cmd_submissions(a: argparse.Namespace) -> int:
    return run(["kaggle", "competitions", "submissions", a.competition], a.dry_run)


def cmd_submit(a: argparse.Namespace) -> int:
    if not re.fullmatch(r"[^/\s]+/[^/\s]+", a.kernel):
        raise OpsError(f"--kernel must be owner/slug, got {a.kernel!r}")
    if a.version < 1:
        raise OpsError("--version must be a positive integer")
    return run(submit_command(a.kernel, a.version, a.message, a.file, a.competition), a.dry_run)


# ---------- command line ----------

def build_parser() -> argparse.ArgumentParser:
    # allow_abbrev=False so that e.g. --y never counts as --yes
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_, needs_yes=None):
        s = sub.add_parser(name, help=help_, allow_abbrev=False)
        s.add_argument("--dry-run", action="store_true", help="print the command instead of running it")
        if needs_yes:
            s.add_argument("--yes", action="store_true", help="explicit approval to run this command")
        s.set_defaults(fn=fn, needs_yes=needs_yes)
        return s

    s = add("push", cmd_push, "stage notebooks/<name> and push it (runs on Kaggle)", "push a notebook")
    s.add_argument("name", help="file name in notebooks/, extension optional")
    s.add_argument("--owner", default=OWNER)
    s.add_argument("--internet", action="store_true", help="enable internet (default off)")
    s.add_argument("--no-gpu", action="store_true", help="CPU session (default GPU T4 x2)")
    s.add_argument("--dataset", action="append", default=[], help="dataset source owner/slug (repeatable)")
    s.add_argument("--kernel-source", action="append", default=[], help="kernel source owner/slug (repeatable)")
    s.add_argument("--competition", action="store_true", help="attach the competition data")
    s.add_argument("--timeout", type=int, help="run-time limit in seconds")
    s.add_argument("--no-run", action="store_true", help="save a version without running it")
    s.add_argument("--build-dir", default=str(BUILD_DIR), help="where to stage the upload folder")

    s = add("status", cmd_status, "status of the latest run of a kernel")
    s.add_argument("kernel", help="owner/slug[/version]")
    s.add_argument("--wait", action="store_true", help="poll until the run ends (exit 0 only if complete)")
    s.add_argument("--interval", type=int, default=60, help="seconds between polls")
    s.add_argument("--max-wait", type=int, default=12 * 3600, help="give up after this many seconds")
    s = add("logs", cmd_logs, "execution log of the latest run")
    s.add_argument("kernel", help="owner/slug[/version]")
    s = add("output", cmd_output, "download the output files of the latest run")
    s.add_argument("kernel", help="owner/slug[/version]")
    s.add_argument("--path", help="target folder (default build/output/<owner>__<slug>)")
    s.add_argument("--file-pattern", help="regex: download only matching output files (the log always comes)")

    s = add("upload-dataset", cmd_upload_dataset, "create or version a PRIVATE dataset", "upload a dataset")
    s.add_argument("folder")
    s.add_argument("--slug", help=f"dataset slug (needed if {DATASET_META} is missing)")
    s.add_argument("--title", help=f"dataset title (needed if {DATASET_META} is missing)")
    s.add_argument("--owner", default=OWNER)
    s.add_argument("--license", default="other", help="license name for new metadata")
    s.add_argument("--version-notes", help="publish a new version with this message instead of creating")

    s = add("quota", cmd_quota, "GPU/TPU quota and the competition's submission limits")
    s.add_argument("--competition", default=COMPETITION)
    s = add("submissions", cmd_submissions, "list our submissions and their scores")
    s.add_argument("--competition", default=COMPETITION)

    s = add("submit", cmd_submit, "submit a notebook version to the competition",
            "submit (uses one of the 5 daily submissions)")
    s.add_argument("--kernel", required=True, help="owner/slug of the notebook")
    s.add_argument("--version", required=True, type=int)
    s.add_argument("-m", "--message", required=True)
    s.add_argument("--file", default="submission.csv", help="output file the notebook produces")
    s.add_argument("--competition", default=COMPETITION)
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    a = build_parser().parse_args(argv)
    if a.needs_yes and not (a.dry_run or a.yes):  # checked before any file is read or written
        print(f"error: refusing to {a.needs_yes} without --yes (use --dry-run to see the command)", file=sys.stderr)
        return 2
    try:
        return a.fn(a)
    except (OpsError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
