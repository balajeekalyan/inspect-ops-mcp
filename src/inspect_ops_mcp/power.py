"""Sample-size planning for paired comparisons of two runs.

The variance of a sample's paired difference is modelled as in Miller (2024), "Adding Error Bars
to Evals": omega^2 + within_a / K_a + within_b / K_b, where omega^2 is how much the true
difference varies between samples, `within` is the epoch-to-epoch variance of one sample's score
and K is the number of epochs. More samples shrink all three terms; more epochs only the last two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

MIN_PILOT_SAMPLES = 20
MAX_SAMPLES = 100_000_000


@dataclass
class ScoreProfile:
    """What one run says about a score: mean, spread between samples and spread between epochs."""

    n: int
    mean: float
    variance: float
    """Variance over samples of the epoch-averaged score."""
    within: float | None
    """Mean epoch-to-epoch variance of one sample's score; None if no sample has two epochs."""
    epochs: float
    """Harmonic mean of scored epochs per sample."""
    binary: bool


def _var(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def profile(epoch_scores: dict[str, list[float]]) -> ScoreProfile:
    """epoch_scores: {sample id: its score in each epoch}."""
    groups = list(epoch_scores.values())
    means = [sum(g) / len(g) for g in groups]
    repeated = [g for g in groups if len(g) > 1]
    dof = sum(len(g) - 1 for g in repeated)
    return ScoreProfile(
        n=len(groups),
        mean=sum(means) / len(means),
        variance=_var(means),
        within=sum(_var(g) * (len(g) - 1) for g in repeated) / dof if repeated else None,
        epochs=len(groups) / sum(1 / len(g) for g in groups),
        binary=all(x in (0.0, 1.0) for g in groups for x in g),
    )


@dataclass
class VarianceModel:
    """Variance of one sample's paired difference, as a function of the drop and the epochs."""

    baseline: ScoreProfile
    candidate: ScoreProfile | None = None
    paired_variance: float | None = None
    """Observed variance of (b - a) per sample, when there is a pilot of both runs."""
    correlation: float = 0.5
    """Assumed correlation of the two runs' per-sample scores, when there is no pilot of both."""

    @property
    def binary(self) -> bool:
        return self.baseline.binary and (self.candidate is None or self.candidate.binary)

    @property
    def epochs_known(self) -> bool:
        return self.baseline.within is not None or (self.candidate is not None and self.candidate.within is not None)

    def at(self, drop: float, epochs: int) -> float:
        a, b = self.baseline, self.candidate or self.baseline
        if self.paired_variance is not None:
            total = self.paired_variance
        else:
            va = vb = a.variance
            if a.binary and a.epochs == 1:
                va, vb = a.mean * (1 - a.mean), (a.mean - drop) * (1 - a.mean + drop)
            total = va + vb - 2 * self.correlation * math.sqrt(va * vb)
        # Swap the epoch noise at the observed number of epochs for the noise at the planned one. A
        # run with one epoch can't be split this way, so more epochs are then assumed not to help.
        seen = sum(p.within / p.epochs for p in (a, b) if p.within is not None)
        planned = sum(p.within / epochs for p in (a, b) if p.within is not None)
        total = max(total - seen, 0.0) + planned
        if self.binary:
            # A 0/1 score can't fall by `drop` without at least this much flipping.
            total = max(total, drop * (1 - drop) / epochs)
        return total


def required_samples(model: VarianceModel, drop: float, epochs: int, power: float, alpha: float) -> int:
    """Samples needed for a two-sided paired test at `alpha` to detect `drop` with probability `power`."""
    v = model.at(drop, epochs)
    z = NormalDist().inv_cdf
    # Under "no difference" the test's variance is E[d^2] = v + drop^2.
    c = z(1 - alpha / 2) * math.sqrt(v + drop * drop) + z(power) * math.sqrt(v)
    if model.binary and epochs == 1:
        # Continuity correction: with 0/1 scores compare_runs uses the discrete exact McNemar test.
        root_n = (c + math.sqrt(c * c + 4 * drop)) / (2 * drop)
    else:
        root_n = c / drop
    # n pairs can't give a two-sided sign-flip p-value below 2^(1-n).
    smallest = math.ceil(1 + math.log2(1 / alpha))
    return max(smallest, math.ceil(min(root_n * root_n, MAX_SAMPLES)))


def detectable_drop(model: VarianceModel, n: int, epochs: int, power: float, alpha: float) -> float | None:
    """Smallest drop that n samples can detect, or None if they can't detect any possible drop."""
    lo, hi = 0.0, max(model.baseline.mean, 0.0) if model.binary else 1.0
    if not model.binary:
        for _ in range(60):
            if required_samples(model, hi, epochs, power, alpha) <= n:
                break
            hi *= 2
    if hi <= 0 or required_samples(model, hi, epochs, power, alpha) > n:
        return None
    for _ in range(50):
        mid = (lo + hi) / 2
        if mid > 0 and required_samples(model, mid, epochs, power, alpha) <= n:
            hi = mid
        else:
            lo = mid
    return hi
