"""Paired comparison statistics for per-sample eval scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PairedResult:
    n: int
    mean_a: float
    mean_b: float
    delta: float
    """mean(b - a): positive means run b scored higher."""
    ci_low: float
    ci_high: float
    confidence: float
    se: float
    p_value: float
    """Two-sided paired sign-flip permutation test of H0: no difference."""
    b_better: int
    a_better: int
    ties: int


def paired_compare(
    a: np.ndarray, b: np.ndarray, *, n_resamples: int = 10_000, confidence: float = 0.95, seed: int = 0
) -> PairedResult:
    """Percentile-bootstrap CI and permutation p-value for the mean paired difference b - a."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of equal length")
    n = len(a)
    if n == 0:
        raise ValueError("no paired samples to compare")
    d = b - a
    delta = float(d.mean())
    rng = np.random.default_rng(seed)

    # bootstrap: resample sample indices (pairs stay together)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = d[idx].mean(axis=1)
    alpha = 1 - confidence
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])

    # permutation: under H0 each paired difference is equally likely to have either sign
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, n))
    null = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(delta) - 1e-12) + 1) / (n_resamples + 1)

    return PairedResult(
        n=n,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta=delta,
        ci_low=float(lo),
        ci_high=float(hi),
        confidence=confidence,
        se=float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        p_value=float(min(1.0, p)),
        b_better=int(np.sum(d > 0)),
        a_better=int(np.sum(d < 0)),
        ties=int(np.sum(d == 0)),
    )
