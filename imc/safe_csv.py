"""Crash-safe submission file: a valid CSV exists from construction on, and is only ever replaced atomically."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

from imc.log import get_logger
from imc.submission import NAN_R, NAN_T, validate_submission, write_submission

log = get_logger("imc.safe_csv")


def write_atomic(rows: list[dict], path: str | Path) -> None:
    """Write `rows` (submission format) to a temp file next to `path`, fsync, then os.replace."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write_submission(rows, tmp)
        with open(tmp, "rb+") as f:
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _is_registered(row: dict) -> bool:
    if row["scene"] == "outliers":
        return False
    return not any(math.isnan(float(x)) for x in row["rotation_matrix"].split(";"))


class SafeSubmission:
    def __init__(self, sample_path: str | Path, out_path: str | Path, allow_worse: bool = False):
        self.sample_path = Path(sample_path)
        self.out_path = Path(out_path)
        self.bak_path = self.out_path.with_name(self.out_path.name + ".bak")
        self.allow_worse = allow_worse
        self._rows: dict[str, list[dict]] = {}        # dataset -> rows, in sample order
        with open(self.sample_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self._rows.setdefault(r["dataset"], []).append(self._fallback_row(r))
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self._flat(), self.out_path)

    @staticmethod
    def _fallback_row(r: dict) -> dict:
        return {"image_id": r["image_id"], "dataset": r["dataset"], "scene": "outliers", "image": r["image"],
                "rotation_matrix": NAN_R, "translation_vector": NAN_T}

    def _flat(self, override: tuple[str, list[dict]] | None = None) -> list[dict]:
        rows: list[dict] = []
        for ds, cur in self._rows.items():
            rows.extend(override[1] if override and override[0] == ds else cur)
        return rows

    def datasets(self) -> list[str]:
        return list(self._rows)

    def registered(self, dataset: str) -> int:
        return sum(_is_registered(r) for r in self._rows.get(dataset, []))

    def _errors(self, path: Path) -> list[str]:
        try:
            return validate_submission(path, self.sample_path)
        except Exception as e:  # unreadable / malformed file
            return [f"{type(e).__name__}: {e}"]

    def replace_folder(self, dataset: str, rows: list[dict], min_ratio: float = 1.0, min_gain: int = 0) -> bool:
        """Swap one folder's rows in. Returns True if the file was updated. Never raises.

        Unless `allow_worse`, the new rows must register >= ceil(min_ratio * currently registered) images and
        >= currently registered + min_gain (min_gain 1: strictly more).
        """
        tmp = self.out_path.with_name(self.out_path.name + ".cand")
        try:
            if dataset not in self._rows:
                log.warning("replace_folder: unknown dataset %s rejected", dataset)
                return False
            rows = [dict(r) for r in rows]
            if any(r.get("dataset") != dataset for r in rows):
                log.warning("replace_folder: %s rows contain another dataset; rejected", dataset)
                return False
            new_reg = sum(_is_registered(r) for r in rows)
            cur = self.registered(dataset)
            need = math.ceil(min_ratio * cur - 1e-9)                         # tolerance: 0.7 * 10 > 7
            if int(min_gain) > 0:
                need = max(need, cur + int(min_gain))
            if not self.allow_worse and new_reg < need:
                log.warning("replace_folder: %s registers %d, too few (current %d, min_ratio %g, min_gain %d); rejected",
                            dataset, new_reg, cur, min_ratio, int(min_gain))
                return False
            write_atomic(self._flat((dataset, rows)), tmp)
            errs = self._errors(tmp)
            if errs:
                log.warning("replace_folder: %s invalid, kept old rows: %s", dataset, errs[:3])
                return False
            write_atomic(self._flat(), self.bak_path)   # last valid state
            os.replace(tmp, self.out_path)
            self._rows[dataset] = rows
            return True
        except Exception as e:
            log.warning("replace_folder: %s failed (%s: %s); kept old file", dataset, type(e).__name__, e)
            return False
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

    def finalize(self) -> bool:
        """Final validation; restore .bak, else rewrite the all-outliers fallback. True if the file is valid."""
        if not self._errors(self.out_path):
            return True
        log.warning("finalize: %s invalid; rewriting newest in-memory state", self.out_path)
        try:
            write_atomic(self._flat(), self.out_path)
            if not self._errors(self.out_path):
                return True
        except Exception as e:
            log.warning("finalize: in-memory rewrite failed (%s: %s)", type(e).__name__, e)
        log.warning("finalize: trying %s", self.bak_path)
        try:
            if self.bak_path.exists() and not self._errors(self.bak_path):
                rows = self._read(self.bak_path)
                write_atomic(rows, self.out_path)
                if not self._errors(self.out_path):
                    self._rows = {ds: [r for r in rows if r["dataset"] == ds] for ds in self._rows}
                    return True
        except Exception as e:
            log.warning("finalize: restore from bak failed (%s: %s)", type(e).__name__, e)
        try:
            for ds, cur in self._rows.items():
                self._rows[ds] = [self._fallback_row(r) for r in cur]
            write_atomic(self._flat(), self.out_path)
        except Exception as e:
            log.error("finalize: fallback write failed (%s: %s)", type(e).__name__, e)
            return False
        return not self._errors(self.out_path)

    @staticmethod
    def _read(path: Path) -> list[dict]:
        with open(path, newline="", encoding="utf-8") as f:
            return [dict(r) for r in csv.DictReader(f)]
