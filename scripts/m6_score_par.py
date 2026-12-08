"""Score M6 CPU-run CSVs per (arm, dataset) in parallel; prints each result as it finishes."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def one(arm, d, path):
    from imc.score import score_subset
    t = time.time()
    df = score_subset(path, [d])
    row = df.iloc[0].to_dict()
    row.update(arm=arm, score_s=round(time.time() - t, 1))
    return row


if __name__ == "__main__":
    base = ROOT / "build/m6/cpu_run/m6_out"
    jobs = []
    for arm in ("base", "cov07"):
        p = str(base / arm / "submission_train.csv")
        for d in sorted(pd.read_csv(p, dtype=str, keep_default_na=False).dataset.unique()):
            jobs.append((arm, d, p))
    rows = []
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex:
        futs = [ex.submit(one, *j) for j in jobs]
        for f in as_completed(futs):
            r = f.result(); rows.append(r); print(len(rows), "/", len(jobs), r, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "build/m6/cpu_run/scores.csv", index=False)
    print("DONE")
