import itertools
from math import comb

import numpy as np
import pytest

from inspect_ops_mcp.stats import holm, mcnemar_exact, newcombe_paired, paired_compare, sign_flip_exact


def test_identical_runs_have_zero_delta_and_p_one():
    a = np.array([1, 0, 1, 1, 0] * 10, dtype=float)
    r = paired_compare(a, a.copy())
    # No flips in 50 samples doesn't prove there is no difference, so the interval has some width.
    assert r.delta == 0 and -0.1 < r.ci_low < 0 < r.ci_high < 0.1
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


def test_mcnemar_matches_hand_checked_tables():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 5) == 2 / 32
    assert mcnemar_exact(2, 12) == pytest.approx(2 * (1 + 14 + 91) / 2**14)
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(12, 2) == mcnemar_exact(2, 12)
    assert mcnemar_exact(400, 600) == pytest.approx(2 * sum(comb(1000, i) for i in range(401)) / 2**1000)


def test_newcombe_is_symmetric_and_handles_extremes():
    lo, hi = newcombe_paired(20, 12, 2, 16)
    assert lo < -0.2 < hi < 0
    assert newcombe_paired(20, 2, 12, 16) == pytest.approx((-hi, -lo))
    assert newcombe_paired(0, 10, 0, 0)[0] == -1.0
    lo, hi = newcombe_paired(10, 0, 0, 0)
    assert lo < 0 < hi


def test_newcombe_covers_the_true_difference():
    rng = np.random.default_rng(0)
    cells = np.array([0.5, 0.15, 0.05, 0.3])  # true b - a = -0.10
    hits = sum(lo <= -0.10 <= hi for lo, hi in (newcombe_paired(*map(int, t)) for t in rng.multinomial(60, cells, 3000)))
    assert 0.93 <= hits / 3000 <= 0.98


def test_exact_sign_flip_matches_enumeration():
    d = np.array([0.5, -0.25, 1.0, 0.0, 0.75, 1 / 3, -1 / 3, 0.5])
    sums = [abs(np.dot(s, d)) for s in itertools.product([-1, 1], repeat=len(d))]
    assert sign_flip_exact(d) == pytest.approx(np.mean(np.array(sums) >= abs(d.sum()) - 1e-9))


def test_exact_sign_flip_equals_mcnemar_on_binary_scores():
    d = np.array([1.0] * 12 + [-1.0] * 2 + [0.0] * 30)
    assert sign_flip_exact(d) == pytest.approx(mcnemar_exact(2, 12))


def test_method_depends_on_the_scores():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 2, 50).astype(float)
    b = rng.integers(0, 2, 50).astype(float)
    assert paired_compare(a, b).p_method == "exact_mcnemar"
    assert paired_compare(a / 2, b).p_method == "exact_sign_flip"
    assert paired_compare(a + rng.random(50) * 0.1, b).p_method == "monte_carlo_sign_flip"


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == [1.0, 1.0]
