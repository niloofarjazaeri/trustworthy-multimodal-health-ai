import numpy as np
import pytest

from healthai import evaluate


@pytest.mark.parametrize("bpm", [50, 90, 160])
def test_spectral_baseline_finds_a_clean_pulse(bpm):
    t = np.arange(512) / 64
    assert evaluate.spectral_hr(np.sin(2 * np.pi * bpm / 60 * t)) == pytest.approx(bpm, abs=2)


def test_metrics():
    m = evaluate.metrics([70, 80], [73, 76])
    assert m["mae"] == 3.5 and m["bias"] == -0.5 and m["rmse"] == pytest.approx(12.5**0.5)


def test_conformal_radius_needs_nine_people():
    assert np.isinf(evaluate.cross_participant_radius(range(8)))
    assert evaluate.cross_participant_radius(range(9)) == 8
    assert evaluate.cross_participant_radius(range(14)) == 13


def test_conformal_radius_covers_new_people():
    draws = np.random.default_rng(0).exponential(size=(4000, 15))
    hits = [d[0] <= evaluate.cross_participant_radius(d[1:]) for d in draws]
    assert 0.9 <= np.mean(hits) < 0.96


def test_risk_coverage_keeps_the_most_certain_windows():
    hr, spread = np.zeros(4), np.array([4.0, 1, 3, 2])
    curve = evaluate.risk_coverage(hr, spread, spread)
    assert curve[0.25] == 1 and curve[1.0] == 2.5


def test_paired_comparison_direction():
    r = evaluate.paired_comparison([1, 2, 3, 4, 5], [2, 3, 4, 5, 7])
    assert r["difference"] < 0 and r["participants_better"] == 5
