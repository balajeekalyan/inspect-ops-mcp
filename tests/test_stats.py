import numpy as np
import pytest

from inspect_ops_mcp.stats import paired_compare


def test_identical_runs_have_zero_delta_and_p_one():
    a = np.array([1, 0, 1, 1, 0] * 10, dtype=float)
    r = paired_compare(a, a.copy())
    assert r.delta == 0 and r.ci_low == 0 and r.ci_high == 0
    assert r.p_value == 1.0 and r.ties == 50


def test_clear_improvement_is_significant():
    rng = np.random.default_rng(1)
    a = rng.binomial(1, 0.4, 400).astype(float)
    b = np.where(rng.random(400) < 0.3, 1.0, a)  # b fixes ~30% of samples
    r = paired_compare(a, b)
    assert r.delta > 0 and r.ci_low > 0 and r.p_value < 0.001
    assert r.a_better == 0 and r.b_better > 0


def test_ci_brackets_delta_and_matches_normal_approx():
    rng = np.random.default_rng(2)
    a, b = rng.random(500), rng.random(500) + 0.05
    r = paired_compare(a, b, n_resamples=20_000)
    assert r.ci_low < r.delta < r.ci_high
    assert r.ci_low == pytest.approx(r.delta - 1.96 * r.se, abs=0.01)


def test_rejects_mismatched_input():
    with pytest.raises(ValueError):
        paired_compare(np.zeros(3), np.zeros(4))
