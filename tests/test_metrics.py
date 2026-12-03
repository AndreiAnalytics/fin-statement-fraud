import numpy as np
import pytest

from src.metrics import bootstrap_ci, lift_at_k, recall_at_k


def test_perfect_ranking_finds_all_frauds_in_top_slice():
    y = np.array([0] * 90 + [1] * 10)
    score = y.astype(float)
    assert recall_at_k(y, score, 0.10) == 1.0
    assert lift_at_k(y, score, 0.10) == pytest.approx(10.0)


def test_inverted_ranking_finds_nothing():
    y = np.array([0] * 90 + [1] * 10)
    assert recall_at_k(y, -y.astype(float), 0.10) == 0.0


def test_random_ranking_has_lift_near_one():
    rng = np.random.default_rng(0)
    y = (rng.random(200_000) < 0.02).astype(int)
    assert lift_at_k(y, rng.random(len(y)), 0.10) == pytest.approx(1.0, abs=0.1)


def test_top_slice_is_at_least_one_row():
    y = np.array([1, 0, 0])
    assert recall_at_k(y, np.array([0.9, 0.1, 0.2]), 0.01) == 1.0


def test_bootstrap_ci_brackets_point_and_detects_better_model():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.05).astype(int)
    good = y + rng.normal(0, 0.5, len(y))
    noise = rng.random(len(y))
    cis, diffs = bootstrap_ci(y, {'good': good, 'noise': noise},
                              lambda a, b: recall_at_k(a, b, 0.10), n_boot=300)
    for point, lo, hi in cis.values():
        assert lo <= point <= hi
    lo, hi = diffs['noise']
    assert lo > 0
