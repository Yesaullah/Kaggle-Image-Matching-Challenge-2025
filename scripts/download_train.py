"""Download training images listed in data/file_list.json, in parallel, into data/ (same relative paths).

python scripts/download_train.py [--exclude imc2023_heritage] [--workers 8] [--only stairs fbk_vineyard] [--dry-run]
Skips files that exist with the listed size; retries failures; verifies sizes at the end. Read-only on Kaggle (downloads).
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = "image-matching-challenge-2025-ongoing"


def fetch(name: str, size: int, retries: int = 4) -> tuple[str, bool, str]:
    dest = ROOT / "data" / name
    for attempt in range(retries):
        if dest.exists() and dest.stat().st_size == size:
            return name, True, "ok"
        cmd = ["kaggle", "competitions", "download", COMP, "-f", name, "-p", str(ROOT / "data"), "-q", "-o"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if dest.exists() and dest.stat().st_size == size:
            return name, True, "ok"
        err = f"rc={r.returncode} {(r.stderr or r.stdout or 'size mismatch').strip()[-300:]}"
        time.sleep(2 * (attempt + 1))
    return name, False, err


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=["imc2023_heritage"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    files = json.load(open(ROOT / "data" / "file_list.json"))
    todo = []
    for f in files:
        parts = f["name"].split("/")
        if parts[0] != "train" or len(parts) < 3:
            continue
        ds = parts[1]
        if ds in a.exclude or (a.only and ds not in a.only):
            continue
        dest = ROOT / "data" / f["name"]
        if not (dest.exists() and dest.stat().st_size == int(f["size"])):
            todo.append((f["name"], int(f["size"])))
    print(f"{len(todo)} files to download", flush=True)
    if a.dry_run:
        return 0
    bad, done, t0 = [], 0, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(fetch, n, s) for n, s in todo]):
            name, ok, msg = fut.result()
            done += 1
            if not ok:
                bad.append((name, msg))
                print("FAILED", name, msg, flush=True)
            if done % 50 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} done, {len(bad)} failed, {time.time()-t0:.0f}s", flush=True)
    for n, m in bad:
        print("FAILED", n, m, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
