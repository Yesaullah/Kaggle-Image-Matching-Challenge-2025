"""M8 prepare child: extract every folder, solve the pair budget, write a handles JSON ({dataset: folder}).

python -m imc.prepare --config CFG --start TS --specs SPECS_JSON --out HANDLES_JSON --cache-root DIR
       [--ext-json EXT_JSON] [--factory imc.features:Extractor] [--devices JSON] [--max-pairs N] [--report REPORT_JSON]

Exit 0 if at least one folder has a loadable pair list, else 1. Extraction stops at start + prepare_frac * (cheap_end - start)
(guard block; IMC_GUARD_SCALE shrinks it). Output JSON files are written atomically.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from .log import get_logger

log = get_logger(__name__)


def _atomic_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def build_specs(spec_json: dict) -> dict:
    from .folders import FolderSpec, image_size
    out = {}
    for ds, s in spec_json.items():
        d = Path(s["image_dir"])
        spec = FolderSpec(ds, d, list(s["images"]))
        for n in spec.images:
            try:
                spec.sizes[n] = image_size(d / n)
            except Exception as e:  # noqa: BLE001  unreadable: extraction marks it failed
                log.warning("size unreadable for %s/%s: %s", ds, n, e)
                spec.sizes[n] = (0, 0)
        out[ds] = spec
    return out


def truncate_pairs(folder, n: int) -> int:
    from . import cache
    from .pairs import PairList
    pl = cache.load_pairs(folder)
    meta = cache.load_pairs_meta(folder)
    k = min(int(n), len(pl))
    cut = PairList(pl.i[:k], pl.j[:k], pl.priority[:k], pl.source[:k], pl.sim[:k])
    cache.save_pairs(folder, cut, {**meta, "n_pairs": k, "truncated_from": len(pl)})
    return k


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--ext-json")
    ap.add_argument("--factory", default="imc.features:Extractor")
    ap.add_argument("--devices")
    ap.add_argument("--max-pairs", type=int)
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    t0 = time.time()
    report: dict = {"folders": {}, "stopped": False, "error": None, "handles": 0}

    def write_report() -> None:
        if a.report:
            try:
                report["wall_s"] = round(time.time() - t0, 2)
                _atomic_json(a.report, report)
            except Exception as e:  # noqa: BLE001
                log.warning("report write failed: %s", e)

    handles_out: dict = {}
    try:
        from . import cache, pipeline
        from .config import load_config
        from .m8 import prepare_stop_time
        cfg = load_config(a.config)
        spec_json = json.loads(Path(a.specs).read_text(encoding="utf-8"))
        specs = build_specs(spec_json)
        if not specs:
            raise RuntimeError("no folders to prepare")
        ext_kw = json.loads(Path(a.ext_json).read_text(encoding="utf-8")) if a.ext_json else {}
        devices = json.loads(a.devices) if a.devices else None
        stop_at = prepare_stop_time(cfg, a.start)
        report["stop_in_s"] = round(stop_at - time.time(), 1)
        stop = threading.Event()
        timer = threading.Timer(max(0.0, stop_at - time.time()), stop.set)
        timer.daemon = True
        timer.start()
        handles = pipeline.prepare_all(specs, cfg, a.factory, ext_kw, devices, stop, a.cache_root)
        report["stopped"] = stop.is_set()
        timer.cancel()
        info: dict = {}
        for d, h in handles.items():
            try:
                pl = cache.load_pairs(h.folder)
                if a.max_pairs is not None:
                    truncate_pairs(h.folder, a.max_pairs)
                    pl = cache.load_pairs(h.folder)
                m = h.manifest()
                nfail = sum(1 for s in m["status"] if s != "ok")
                report["folders"][d] = {"images": len(m["images"]), "failed_images": nfail, "n_pairs": len(pl), "folder": str(h.folder)}
                handles_out[d] = str(h.folder)
                info = cache.load_pairs_meta(h.folder)
            except Exception as e:  # noqa: BLE001  no pair list: folder not usable by the runner
                report["folders"][d] = {"images": len(specs[d].images), "n_pairs": None, "error": f"{type(e).__name__}: {e}"}
        for d in specs:
            report["folders"].setdefault(d, {"images": len(specs[d].images), "n_pairs": None, "extracted": False})
        report["extract"] = {k: v for k, v in info.items() if k != "per_folder"}
    except Exception as e:  # noqa: BLE001
        report["error"] = f"{type(e).__name__}: {e}"
        report["traceback"] = traceback.format_exc()[-2000:]
        log.error("prepare failed: %s", report["error"])
    report["handles"] = len(handles_out)
    write_report()
    if handles_out:
        _atomic_json(a.out, handles_out)
        return 0
    return 1


if __name__ == "__main__":
    code = main()
    for s in (sys.stdout, sys.stderr):
        try:
            s.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(code)
