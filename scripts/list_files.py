"""List every file of a competition via the Kaggle CLI (paginated) and save name/size JSON.

Read-only. Usage: python scripts/list_files.py [competition] [out.json]
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def list_files(competition: str, max_pages: int = 200) -> list[dict]:
    files: list[dict] = []
    token: str | None = None
    for _ in range(max_pages):
        cmd = ["kaggle", "competitions", "files", competition, "--format", "json", "--page-size", "200"]
        if token:
            cmd += ["--page-token", token]
        for attempt in range(4):  # transient network errors happen
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
            out = r.stdout
            start = out.find("[")
            if r.returncode == 0 and start >= 0:
                break
            time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"kaggle files failed: {out[:300]!r} {r.stderr[:300]!r}")
        files += json.loads(out[start:])
        m = re.search(r"Next Page Token = (\S+)", out)
        token = m.group(1) if m else None
        if not token:
            return files
    raise RuntimeError("too many pages")


def main() -> None:
    comp = sys.argv[1] if len(sys.argv) > 1 else "image-matching-challenge-2025-ongoing"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "file_list.json"
    files = list_files(comp)
    out.write_text(json.dumps([{"name": f["name"], "size": f["size"]} for f in files]), encoding="utf-8")
    print(f"{len(files)} files -> {out}")


if __name__ == "__main__":
    main()
