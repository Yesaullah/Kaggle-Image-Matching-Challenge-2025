import pytest

import imc
from imc.config import load_config
from imc.log import get_logger


def test_package_imports():
    assert imc.__version__


def test_config_loads():
    cfg = load_config("configs/default.yaml")
    assert cfg["competition"] == "image-matching-challenge-2025-ongoing"


def test_config_missing():
    with pytest.raises(FileNotFoundError):
        load_config("configs/nope.yaml")


def test_logger_idempotent():
    a = get_logger("imc.test")
    b = get_logger("imc.test")
    assert a is b and len(a.handlers) == 1
