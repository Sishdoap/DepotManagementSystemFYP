"""Tests for the M9 inputs built from the measured arrivals (scripts/run_m9_evaluation.py)."""

import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
for p in (root_dir, root_dir / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pytest

from run_m9_evaluation import class_mix, normalised_factors, real_rates

SUMMARY = {"capacity_class_mix": {"medium": 169, "heavy": 90, "unknown": 31, "light": 5},
           "rate_per_minute": {"all": 0.079, "day": 0.13512, "night": 0.028, "busiest_hour": 0.2833}}


def test_class_mix_shares():
    mix = class_mix(SUMMARY)
    assert sum(mix.values()) == pytest.approx(1.0)
    assert mix["heavy"] == pytest.approx(90 / 295)


def test_factors_keep_mean_service_time():
    mix = class_mix(SUMMARY)
    f = normalised_factors({"light": 0.7, "medium": 1.0, "heavy": 1.3}, mix)
    assert sum(mix[c] * f[c] for c in mix) == pytest.approx(1.0)
    assert f["heavy"] / f["medium"] == pytest.approx(1.3)
    assert f["unknown"] == pytest.approx(f["medium"])           # unlisted class -> factor 1


def test_real_rates_are_day_and_busiest_hour():
    assert real_rates(SUMMARY) == (0.135, 0.283)
