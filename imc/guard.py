"""One wall-clock budget for the whole run: absolute phase times measured from the true start.

Phases (monotone): cheap_end <= map_end <= final_write_at <= hard_exit_at.
Env overrides (for tests and Kaggle dry runs), read by `Deadline.from_cfg`:
  IMC_GUARD_SCALE          multiplies every phase length (e.g. 0.001 turns hours into seconds)
  IMC_GUARD_<PHASE>_S      sets one phase length in seconds, e.g. IMC_GUARD_MAP_END_S=40
                           (<PHASE> is CHEAP_END, MAP_END, FINAL_WRITE, HARD_EXIT; applied before the scale)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Mapping

PHASES = ("cheap_end", "map_end", "final_write_at", "hard_exit_at")
_CFG_KEYS = {"cheap_end": "cheap_end_s", "map_end": "map_end_s",
             "final_write_at": "final_write_s", "hard_exit_at": "hard_exit_s"}
_ENV_KEYS = {"cheap_end": "IMC_GUARD_CHEAP_END_S", "map_end": "IMC_GUARD_MAP_END_S",
             "final_write_at": "IMC_GUARD_FINAL_WRITE_S", "hard_exit_at": "IMC_GUARD_HARD_EXIT_S"}
_DEFAULTS = {"cheap_end_s": 26100.0, "map_end_s": 28200.0, "final_write_s": 28800.0, "hard_exit_s": 29400.0}


@dataclass(frozen=True)
class Deadline:
    start: float
    cheap_end: float
    map_end: float
    final_write_at: float
    hard_exit_at: float

    def __post_init__(self) -> None:
        t = [getattr(self, p) for p in PHASES]
        if not (self.start <= t[0] <= t[1] <= t[2] <= t[3]):
            raise ValueError(f"deadline phases must satisfy start <= {' <= '.join(PHASES)}; got {self}")

    def at(self, phase: str) -> float:
        if phase not in PHASES:
            raise KeyError(f"unknown phase {phase!r}; expected one of {PHASES}")
        return getattr(self, phase)

    def elapsed(self) -> float:
        return time.time() - self.start

    def remaining(self, phase: str) -> float:
        """Seconds until `phase` (negative once it has passed)."""
        return self.at(phase) - time.time()

    def expired(self, phase: str) -> bool:
        return self.remaining(phase) <= 0.0

    def slice(self, want_s: float, phase: str, floor_s: float = 0.0) -> float:
        """A time share: max(want_s, floor_s), but never more than what is left until `phase`, never negative."""
        left = max(0.0, self.remaining(phase))
        return min(max(float(want_s), float(floor_s)), left)

    @classmethod
    def from_cfg(cls, cfg_guard: Mapping | None, start: float | None = None) -> "Deadline":
        """Build from the `guard:` config block (seconds after start), then apply env overrides."""
        g = {**_DEFAULTS, **(dict(cfg_guard) if cfg_guard else {})}
        secs: dict[str, float] = {}
        for p in PHASES:
            v = float(g[_CFG_KEYS[p]])
            env = os.environ.get(_ENV_KEYS[p])
            if env:
                v = float(env)
            secs[p] = v
        scale = float(os.environ.get("IMC_GUARD_SCALE") or 1.0)
        t0 = time.time() if start is None else float(start)
        return cls(t0, **{p: t0 + secs[p] * scale for p in PHASES})
