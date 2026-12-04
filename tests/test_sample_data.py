"""Unit tests for generate_sample_data (defined identically in ModernEVAnalytics.py and RL/RL.py).

The ModernEVAnalytics plotting methods draw on axes and return nothing; asserting
that matplotlib was called would test nothing, so they are not unit-tested.
"""
from datetime import timedelta

import pytest

KEYS = {"timestamps", "loads", "efficiency", "temperature", "voltage", "current", "power_factor",
        "costs", "prices", "emissions", "renewable_ratio"}


@pytest.fixture(params=["analytics", "rl"])
def generate(request):
    return request.getfixturevalue(request.param).generate_sample_data


@pytest.mark.parametrize("days", [1, 3, 7])
def test_one_value_per_hour_for_every_series(generate, days):
    charging, battery = generate(days)
    assert set(charging) == KEYS
    assert all(len(v) == days * 24 for v in charging.values())
    assert battery["health_values"].shape == (100,)


def test_timestamps_are_one_hour_apart(generate):
    charging, _ = generate(2)
    ts = charging["timestamps"]
    assert all(b - a == timedelta(hours=1) for a, b in zip(ts, ts[1:]))


def test_zero_days_gives_empty_series(generate):
    charging, battery = generate(0)
    assert all(v == [] for v in charging.values())
    assert battery["health_values"].shape == (100,)


def test_deterministic_series_follow_their_formula(generate):
    """Prices and renewable ratio have no noise: 0.15 + 0.05 sin(i*pi/24), 0.3 + 0.2 sin(i*pi/24)."""
    import math
    charging, _ = generate(1)
    assert charging["prices"][12] == pytest.approx(0.20)
    assert charging["renewable_ratio"][12] == pytest.approx(0.5)
    assert charging["prices"][0] == pytest.approx(0.15) and charging["renewable_ratio"][0] == pytest.approx(0.3)
    assert min(charging["renewable_ratio"]) >= 0.3 - 1e-12 and max(charging["prices"]) <= 0.2 + 1e-12
    assert math.isclose(charging["prices"][6], 0.15 + 0.05 * math.sin(math.pi / 4))
