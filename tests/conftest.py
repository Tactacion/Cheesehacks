"""Load RL/RL.py and ModernEVAnalytics.py by file path with a headless matplotlib
backend. RL/ has no __init__.py and the module shares the directory's name."""
import importlib.util
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def rl():
    pytest.importorskip("torch")
    return _load("ev_rl", ROOT / "RL" / "RL.py")


@pytest.fixture(scope="session")
def analytics():
    return _load("ev_analytics", ROOT / "ModernEVAnalytics.py")
