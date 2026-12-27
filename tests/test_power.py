import numpy as np
import pytest

from inspect_ops_mcp.power import ScoreProfile, VarianceModel, detectable_drop, profile, required_samples
from inspect_ops_mcp.stats import mcnemar_exact, sign_flip_exact


def binary(p: float) -> ScoreProfile:
    return ScoreProfile(n=0, mean=p, variance=p * (1 - p), within=None, epochs=1.0, binary=True)


@pytest.mark.parametrize("p,drop,rho", [(0.8, 0.05, 0.5), (0.5, 0.1, 0.0), (0.9, 0.2, 0.3)])
def test_planned_samples_give_the_promised_power_with_the_exact_test(p, drop, rho):
    model = VarianceModel(binary(p), correlation=rho)
    n = required_samples(model, drop, 1, 0.8, 0.05)
    flips = model.at(drop, 1) + drop**2  # P(right->wrong) + P(wrong->right)
    down, up = (flips + drop) / 2, (flips - drop) / 2
    tables = np.random.default_rng(0).multinomial(n, [down, up, 1 - flips], 3000)
    power = np.mean([mcnemar_exact(int(x), int(y)) < 0.05 for x, y, _ in tables])
    assert 0.77 <= power <= 0.86


def test_epoch_plan_learned_from_a_pilot_gives_the_promised_power():
    rng = np.random.default_rng(1)

    def simulate(n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        pa = rng.beta(2, 1, n)
        pb = np.clip(pa - 0.08, 0, 1)
        return (rng.random((n, k)) < pa[:, None]).astype(float), (rng.random((n, k)) < pb[:, None]).astype(float)

    a, b = simulate(4000, 2)  # a large pilot, so this tests the model rather than pilot noise
    pa, pb = (profile({str(i): list(r) for i, r in enumerate(x)}) for x in (a, b))
    model = VarianceModel(pa, pb, paired_variance=float((b.mean(1) - a.mean(1)).var(ddof=1)))
    drop = float(a.mean() - b.mean())
    n = required_samples(model, drop, 4, 0.8, 0.05)
    assert n < required_samples(model, drop, 1, 0.8, 0.05) / 2  # epochs help: most of the noise is within samples
    hits = []
    for _ in range(600):
        x, y = simulate(n, 4)
        hits.append(sign_flip_exact(y.mean(1) - x.mean(1)) < 0.05)
    assert 0.74 <= np.mean(hits) <= 0.87


def test_smaller_drops_and_lower_correlation_need_more_samples():
    m = VarianceModel(binary(0.7), correlation=0.5)
    assert required_samples(m, 0.02, 1, 0.8, 0.05) > 4 * required_samples(m, 0.05, 1, 0.8, 0.05)
    assert required_samples(VarianceModel(binary(0.7), correlation=0.0), 0.05, 1, 0.8, 0.05) > \
        required_samples(m, 0.05, 1, 0.8, 0.05)


def test_detectable_drop_inverts_required_samples():
    m = VarianceModel(binary(0.7), correlation=0.5)
    drop = detectable_drop(m, 500, 1, 0.8, 0.05)
    assert required_samples(m, drop, 1, 0.8, 0.05) == pytest.approx(500, abs=1)
    assert detectable_drop(m, 3, 1, 0.8, 0.05) is None


def test_a_pilot_without_flips_does_not_promise_a_tiny_sample():
    m = VarianceModel(binary(0.9), binary(0.9), paired_variance=0.0)
    assert required_samples(m, 0.05, 1, 0.8, 0.05) > 100


def test_profile_separates_epoch_noise():
    p = profile({"x": [1.0, 0.0], "y": [1.0, 1.0], "z": [0.0]})
    assert p.within == pytest.approx(0.25) and p.binary and p.n == 3 and p.mean == pytest.approx(0.5)
    assert p.epochs == pytest.approx(3 / (0.5 + 0.5 + 1))
    assert profile({"x": [1.0], "y": [0.0]}).within is None
