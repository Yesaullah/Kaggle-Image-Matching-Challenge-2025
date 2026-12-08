import time

import pytest

from imc.config import load_config
from imc.guard import Deadline


def mk(now, c=10, m=20, f=30, h=40):
    return Deadline(now, now + c, now + m, now + f, now + h)


def test_slice_never_exceeds_remaining():
    d = mk(time.time())
    assert d.slice(5, "cheap_end") == 5
    assert d.slice(1000, "cheap_end") <= 10
    assert d.slice(1, "cheap_end", floor_s=4) == 4          # floor applies while it fits
    assert d.slice(1, "cheap_end", floor_s=1000) <= 10      # floor never beats remaining


def test_slice_never_negative_after_expiry():
    d = mk(time.time() - 100)
    assert d.expired("hard_exit_at") and d.remaining("cheap_end") < 0
    assert d.slice(5, "cheap_end", floor_s=2) == 0.0


def test_monotone_validation():
    now = time.time()
    with pytest.raises(ValueError):
        Deadline(now, now + 20, now + 10, now + 30, now + 40)
    with pytest.raises(ValueError):
        Deadline(now, now - 1, now + 10, now + 30, now + 40)
    with pytest.raises(KeyError):
        mk(now).remaining("nope")


def test_from_cfg_defaults_and_scale(monkeypatch):
    for k in ("IMC_GUARD_SCALE", "IMC_GUARD_MAP_END_S", "IMC_GUARD_HARD_EXIT_S"):
        monkeypatch.delenv(k, raising=False)
    cfg = load_config("configs/default.yaml")
    d = Deadline.from_cfg(cfg["guard"], start=1000.0)
    assert (d.cheap_end, d.map_end, d.final_write_at, d.hard_exit_at) == (
        1000 + 26100, 1000 + 28200, 1000 + 28800, 1000 + 29400)
    monkeypatch.setenv("IMC_GUARD_SCALE", "0.001")
    d = Deadline.from_cfg(cfg["guard"], start=1000.0)
    assert d.hard_exit_at == pytest.approx(1000 + 29.4)
    monkeypatch.setenv("IMC_GUARD_MAP_END_S", "27000")        # per-phase override, then scaled
    d = Deadline.from_cfg(cfg["guard"], start=1000.0)
    assert d.map_end == pytest.approx(1000 + 27)


def test_from_cfg_env_breaking_monotone_raises(monkeypatch):
    monkeypatch.delenv("IMC_GUARD_SCALE", raising=False)
    monkeypatch.setenv("IMC_GUARD_HARD_EXIT_S", "1")
    with pytest.raises(ValueError):
        Deadline.from_cfg({}, start=0.0)
