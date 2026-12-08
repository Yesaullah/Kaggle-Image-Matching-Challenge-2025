"""Score an M8 submission.csv per dataset in parallel. usage: m8_score_par.py CSV OUT.csv [workers]"""
import sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def one(d, path):
    from imc.score import score_subset
    t = time.time()
    row = score_subset(path, [d]).iloc[0].to_dict()
    row["score_s"] = round(time.time() - t, 1)
    return row

if __name__ == "__main__":
    csv, out = sys.argv[1], sys.argv[2]
    w = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    ds = sorted(pd.read_csv(csv, dtype=str, keep_default_na=False).dataset.unique())
    rows = []
    with ProcessPoolExecutor(max_workers=w) as ex:
        futs = [ex.submit(one, d, csv) for d in ds]
        for f in as_completed(futs):
            r = f.result(); rows.append(r); print(len(rows), "/", len(ds), r, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("DONE")
