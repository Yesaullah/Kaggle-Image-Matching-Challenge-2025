"""Tests for scripts/kaggle_ops.py. None of them may reach the real kaggle CLI: in-process tests replace
`execute`, and the subprocess tests run with an empty PATH."""
import importlib.util
import json
import os
import py_compile
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
OPS = ROOT / "scripts" / "kaggle_ops.py"
spec = importlib.util.spec_from_file_location("kaggle_ops", OPS)
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)

COMP = "image-matching-challenge-2025-ongoing"


@pytest.fixture(autouse=True)
def calls(monkeypatch, tmp_path):
    """Replace the CLI runner. `calls.replies` holds (exit code, stdout) pairs to hand out in order."""
    class Calls(list):
        replies: list = []

    seen = Calls()
    seen.replies = []

    def fake_execute(cmd):
        seen.append(cmd)
        assert seen.replies, f"unexpected kaggle call: {cmd}"
        return seen.replies.pop(0)

    monkeypatch.setattr(ops, "execute", fake_execute)
    monkeypatch.setattr(ops, "BUILD_DIR", tmp_path / "default_build")
    return seen


@pytest.fixture
def upload_dir(tmp_path):
    d = tmp_path / "upload"
    d.mkdir()
    (d / "weights.bin").write_bytes(b"abc")
    return d


def tree(path):
    return sorted((p.relative_to(path).as_posix(), p.stat().st_size) for p in path.rglob("*"))


def dry_lines(text):
    return [shlex.split(line[len("[dry-run] "):]) for line in text.splitlines() if line.startswith("[dry-run] ")]


def test_env_check_compiles(tmp_path):
    py_compile.compile(str(ROOT / "notebooks" / "env_check.py"), cfile=str(tmp_path / "env.pyc"), doraise=True)


# ---------- metadata ----------

def test_kernel_metadata_defaults():
    meta = ops.kernel_metadata("env_check", "env_check.py")
    assert meta["id"] == "k230076murtazajafri/imc-env-check" and meta["title"] == "imc env check"
    assert meta["code_file"] == "env_check.py" and meta["kernel_type"] == "script" and meta["language"] == "python"
    assert meta["is_private"] is True and meta["enable_gpu"] is True
    assert meta["enable_internet"] is False and meta["enable_tpu"] is False
    assert meta["dataset_sources"] == meta["kernel_sources"] == meta["competition_sources"] == []


def test_kernel_metadata_options():
    meta = ops.kernel_metadata("run", "run.ipynb", gpu=False, internet=True, datasets=["me/data-set"],
                               kernels=["me/kern"], competition=True)
    assert meta["kernel_type"] == "notebook" and meta["enable_gpu"] is False and meta["enable_internet"] is True
    assert meta["dataset_sources"] == ["me/data-set"] and meta["kernel_sources"] == ["me/kern"]
    assert meta["competition_sources"] == [COMP]


def test_kernel_title_must_match_slug():
    with pytest.raises(ops.OpsError):
        ops.kernel_metadata("a__b", "a__b.py")


# ---------- dry run ----------

def test_push_dry_run_command_and_metadata(tmp_path, capsys, calls):
    build = tmp_path / "build"
    assert ops.main(["push", "env_check", "--dry-run", "--build-dir", str(build)]) == 0
    out = capsys.readouterr().out
    assert dry_lines(out) == [["kaggle", "kernels", "push", "-p", str(build.resolve() / "kernels" / "env_check"),
                               "--accelerator", "NvidiaTeslaT4"]]
    meta = json.loads(out[out.index("{"):out.rindex("}") + 1])
    assert meta == ops.kernel_metadata("env_check", "env_check.py")
    assert not calls


def test_push_flags(capsys):
    assert ops.main(["push", "env_check.py", "--dry-run", "--internet", "--no-gpu", "--dataset", "me/data-set",
                     "--timeout", "600", "--no-run"]) == 0
    out = capsys.readouterr().out
    assert '"enable_internet": true' in out and '"enable_gpu": false' in out and '"me/data-set"' in out
    cmd = dry_lines(out)[0]
    assert "--accelerator" not in cmd and cmd[-3:] == ["-t", "600", "--no-run"]


@pytest.mark.parametrize("name", ["nope", "../scripts/score", str(OPS)])
def test_push_only_from_notebooks(name, capsys):
    assert ops.main(["push", name, "--dry-run"]) == 1
    assert "[dry-run]" not in capsys.readouterr().out


def test_readonly_dry_runs(capsys, calls):
    out_dir = ops.BUILD_DIR / "x"
    for argv in (["status", "a/b", "--wait"], ["logs", "a/b"], ["output", "a/b", "--path", str(out_dir)],
                 ["quota"], ["submissions"]):
        assert ops.main([*argv, "--dry-run"]) == 0
    assert dry_lines(capsys.readouterr().out) == [
        ["kaggle", "kernels", "status", "a/b"],
        ["kaggle", "kernels", "logs", "a/b"],
        ["kaggle", "kernels", "output", "a/b", "-p", str(out_dir.resolve()), "-o"],
        ["kaggle", "quota"],
        ["kaggle", "competitions", "submission-limits", COMP],
        ["kaggle", "competitions", "submissions", COMP],
    ]
    assert not calls


def test_output_file_pattern(capsys, calls):
    assert ops.main(["output", "a/b", "--file-pattern", r"\.json$", "--dry-run"]) == 0
    assert dry_lines(capsys.readouterr().out)[0][-2:] == ["--file-pattern", r"\.json$"]
    assert not calls


@pytest.mark.parametrize("name", ["m3_builder", "m3_smoke"])
def test_m3_notebooks_compile_and_slug(tmp_path, name):
    py_compile.compile(str(ROOT / "notebooks" / f"{name}.py"), cfile=str(tmp_path / "x.pyc"), doraise=True)
    assert ops.kernel_metadata(name, f"{name}.py")["id"] == f"k230076murtazajafri/imc-{name.replace('_', '-')}"


def test_submit_dry_run_command(capsys):
    assert ops.main(["submit", "--kernel", "a/b", "--version", "3", "-m", "hello world", "--dry-run"]) == 0
    assert capsys.readouterr().out.strip() == (
        f"[dry-run] kaggle competitions submit {COMP} -k a/b -v 3 -f submission.csv -m 'hello world'")


@pytest.mark.parametrize("kernel,version", [("slug-only", "1"), ("a/b/c", "1"), ("a/b", "0")])
def test_submit_rejects_bad_values(kernel, version, capsys):
    assert ops.main(["submit", "--kernel", kernel, "--version", version, "-m", "x", "--dry-run"]) == 1
    assert "[dry-run]" not in capsys.readouterr().out


def test_upload_dry_run_commands(upload_dir, capsys):
    base = ["upload-dataset", str(upload_dir), "--slug", "imc-weights", "--title", "IMC weights", "--dry-run"]
    assert ops.main(base) == 0
    assert ops.main([*base, "--version-notes", "second try"]) == 0
    out = capsys.readouterr().out
    folder = str(upload_dir.resolve())
    assert dry_lines(out) == [
        ["kaggle", "datasets", "create", "-p", folder, "-r", "zip"],
        ["kaggle", "datasets", "version", "-p", folder, "-m", "second try", "-r", "zip"],
    ]
    assert '"id": "k230076murtazajafri/imc-weights"' in out and "weights.bin" in out
    assert "--public" not in out and "-u" not in dry_lines(out)[0]


def test_dry_run_writes_nothing(tmp_path, upload_dir, calls):
    before = tree(tmp_path)
    build = tmp_path / "build"
    assert ops.main(["push", "env_check", "--dry-run", "--build-dir", str(build)]) == 0
    assert ops.main(["push", "env_check", "--dry-run", "--yes", "--build-dir", str(build)]) == 0  # dry-run wins
    assert ops.main(["output", "a/b", "--dry-run"]) == 0
    assert ops.main(["upload-dataset", str(upload_dir), "--slug", "imc-weights", "--title", "IMC weights",
                     "--dry-run"]) == 0
    assert tree(tmp_path) == before and not calls


@pytest.mark.parametrize("slug,title", [("short", "A good title"), ("good-slug", "tiny"), ("s" * 51, "A good title")])
def test_upload_rejects_what_the_cli_rejects(upload_dir, slug, title, capsys):
    assert ops.main(["upload-dataset", str(upload_dir), "--slug", slug, "--title", title, "--dry-run"]) == 1
    assert "[dry-run]" not in capsys.readouterr().out


def test_upload_rejects_data_folder_and_secrets(monkeypatch, tmp_path, upload_dir):
    flags = ["--slug", "imc-weights", "--title", "IMC weights", "--dry-run"]
    for folder in (ROOT, ROOT / "data"):
        assert ops.main(["upload-dataset", str(folder), *flags]) == 1
    monkeypatch.setattr(ops, "DATA_DIR", upload_dir / "inner")
    assert ops.main(["upload-dataset", str(upload_dir), *flags]) == 1
    monkeypatch.setattr(ops, "DATA_DIR", tmp_path / "elsewhere")
    (upload_dir / "sub").mkdir()
    (upload_dir / "sub" / "kaggle.json").write_text("dummy")
    assert ops.main(["upload-dataset", str(upload_dir), *flags]) == 1


def test_upload_rejects_metadata_mismatch(upload_dir):
    meta = {"title": "IMC weights", "id": "someone-else/imc-weights", "licenses": [{"name": "other"}]}
    (upload_dir / "dataset-metadata.json").write_text(json.dumps(meta))
    assert ops.main(["upload-dataset", str(upload_dir), "--dry-run"]) == 1
    meta["id"] = "k230076murtazajafri/imc-weights"
    (upload_dir / "dataset-metadata.json").write_text(json.dumps(meta))
    assert ops.main(["upload-dataset", str(upload_dir), "--dry-run"]) == 0
    assert ops.main(["upload-dataset", str(upload_dir), "--slug", "other-slug", "--dry-run"]) == 1


# ---------- refusal ----------

REFUSED = [
    ["push", "env_check"],
    ["submit", "--kernel", "a/b", "--version", "1", "-m", "x"],
    ["upload-dataset", "somefolder", "--slug", "imc-weights", "--title", "IMC weights"],
]


@pytest.mark.parametrize("argv", REFUSED)
def test_refuses_without_yes(argv, tmp_path, capsys, calls):
    assert ops.main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "--yes" in captured.err
    assert not calls and not list(tmp_path.iterdir())


@pytest.mark.parametrize("argv", REFUSED)
def test_abbreviated_yes_is_rejected(argv, calls):
    with pytest.raises(SystemExit) as e:
        ops.main([*argv, "--ye"])
    assert e.value.code == 2 and not calls


def cli(tmp_path, *argv):
    """The script as a real process, with PATH emptied so that `kaggle` cannot be found."""
    env = {**os.environ, "PATH": ""}
    return subprocess.run([sys.executable, "-B", str(OPS), *argv], capture_output=True, text=True, env=env,
                          cwd=tmp_path)


@pytest.mark.parametrize("argv", REFUSED)
def test_process_exit_code_on_refusal(argv, tmp_path):
    r = cli(tmp_path, *argv)
    assert r.returncode == 2 and r.stdout == "" and "--yes" in r.stderr


def test_process_dry_run_and_missing_cli(tmp_path):
    r = cli(tmp_path, "quota", "--dry-run")
    assert r.returncode == 0 and "[dry-run] kaggle quota" in r.stdout
    r = cli(tmp_path, "quota")
    assert r.returncode == 1 and "not found on PATH" in r.stderr


# ---------- real-run paths, with the CLI faked ----------

def test_push_stages_files_and_reports_version(tmp_path, capsys, calls):
    build = tmp_path / "build"
    calls.replies = [(0, "Kernel version 4 successfully pushed.  Please check progress at https://x\n")]
    assert ops.main(["push", "env_check", "--yes", "--build-dir", str(build)]) == 0
    folder = build / "kernels" / "env_check"
    assert sorted(p.name for p in folder.iterdir()) == ["env_check.py", "kernel-metadata.json"]
    assert json.loads((folder / "kernel-metadata.json").read_text()) == ops.kernel_metadata("env_check", "env_check.py")
    assert (folder / "env_check.py").read_bytes() == (ROOT / "notebooks" / "env_check.py").read_bytes()
    assert "kernel version: 4" in capsys.readouterr().out


@pytest.mark.parametrize("reply", [
    (0, "Kernel push error: Maximum weekly GPU quota reached\n"),
    (0, "The following are not valid dataset sources and could not be added to the kernel: ['a/b']\n"
        "Kernel version 2 successfully pushed.  Please check progress at https://x\n"),
    (0, "something unexpected\n"),
    (1, ""),
])
def test_push_failures_are_nonzero(tmp_path, calls, reply):
    calls.replies = [reply]
    assert ops.main(["push", "env_check", "--yes", "--build-dir", str(tmp_path / "b")]) == 1


@pytest.mark.parametrize("notes,reply,expected", [
    (None, "Your private Dataset is being created. Please check progress at https://x\n", 0),
    (None, "Dataset creation error: slug already in use\n", 1),
    ("v2", "Dataset version is being created. Please check progress at https://x\n", 0),
    ("v2", "Dataset version creation error: nope\n", 1),
])
def test_upload_result(upload_dir, calls, notes, reply, expected):
    calls.replies = [(0, reply)]
    argv = ["upload-dataset", str(upload_dir), "--slug", "imc-weights", "--title", "IMC weights", "--yes"]
    assert ops.main(argv + (["--version-notes", notes] if notes else [])) == expected
    assert (upload_dir / "dataset-metadata.json").exists()


def test_submit_with_yes_runs_once(calls):
    calls.replies = [(0, "Submitted\n")]
    assert ops.main(["submit", "--kernel", "a/b", "--version", "2", "-m", "x", "--yes"]) == 0
    assert calls == [ops.submit_command("a/b", 2, "x")]


@pytest.mark.parametrize("final,expected", [("KernelWorkerStatus.COMPLETE", 0), ("error", 1),
                                            ("KernelWorkerStatus.CANCEL_ACKNOWLEDGED", 1)])
def test_status_wait(monkeypatch, calls, final, expected):
    monkeypatch.setattr(ops.time, "sleep", lambda s: None)
    calls.replies = [(0, 'a/b has status "KernelWorkerStatus.QUEUED"\n'), (1, ""),
                     (0, 'a/b has status "running"\n'), (0, f'a/b has status "{final}"\n')]
    assert ops.main(["status", "a/b", "--wait"]) == expected
    assert len(calls) == 4


def test_status_wait_keeps_polling_a_new_script(monkeypatch, calls):
    monkeypatch.setattr(ops.time, "sleep", lambda s: None)
    calls.replies = [(0, f'a/b has status "KernelWorkerStatus.{s}"\n') for s in ("NEW_SCRIPT", "RUNNING", "COMPLETE")]
    assert ops.main(["status", "a/b", "--wait"]) == 0
    assert len(calls) == 3


def test_status_wait_gives_up(monkeypatch, calls):
    monkeypatch.setattr(ops.time, "sleep", lambda s: None)
    calls.replies = [(1, "")] * 3
    assert ops.main(["status", "a/b", "--wait"]) == 1
    calls.replies = [(0, 'a/b has status "running"\n')]
    assert ops.main(["status", "a/b", "--wait", "--max-wait", "0"]) == 3
