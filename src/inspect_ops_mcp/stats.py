"""Paired comparison statistics for per-sample eval scores."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_MAX_DENOMINATOR = 1000
_MAX_EXACT_WORK = 50_000_000
_BLOCK_CELLS = 4_000_000


@dataclass
class PairedResult:
    n: int
    mean_a: float
    mean_b: float
    delta: float
    """mean(b - a): positive means run b scored higher."""
    ci_low: float
    ci_high: float
    ci_method: str
    """'newcombe' (0/1 scores) or 'bootstrap'."""
    confidence: float
    se: float
    p_value: float
    """Two-sided p-value for H0: no difference."""
    p_method: str
    """'exact_mcnemar' (0/1 scores), 'exact_sign_flip', or 'monte_carlo_sign_flip'."""
    b_better: int
    a_better: int
    ties: int


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts (only a right, only b right)."""
    n, k = a_only + b_only, min(a_only, b_only)
    term = tail = 1  # C(n, 0)
    for i in range(1, k + 1):
        term = term * (n - i + 1) // i
        tail += term
    return min(1.0, 2 * tail / 2**n)


def _wilson(p: float, n: int, z: float) -> tuple[float, float]:
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def newcombe_paired(both: int, a_only: int, b_only: int, neither: int, confidence: float = 0.95) -> tuple[float, float]:
    """Interval for the accuracy difference b - a in a paired 2x2 table (Newcombe 1998, method 10)."""
    n = both + a_only + b_only + neither
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    pa, pb = (both + a_only) / n, (both + b_only) / n
    la, ua = _wilson(pa, n, z)
    lb, ub = _wilson(pb, n, z)
    margins = (both + a_only) * (b_only + neither) * (both + b_only) * (a_only + neither)
    phi = 0.0
    if margins:
        cross = both * neither - a_only * b_only
        if cross > 0:
            cross = max(cross - n / 2, 0)
        phi = cross / math.sqrt(margins)

    def dist(x: float, y: float) -> float:
        return math.sqrt(max(0.0, x * x - 2 * phi * x * y + y * y))

    delta = pb - pa
    return max(-1.0, delta - dist(pb - lb, ua - pa)), min(1.0, delta + dist(ub - pb, pa - la))


def _as_integers(d: np.ndarray) -> np.ndarray | None:
    """d times its smallest common denominator (epoch averages of 0/1 scores have small ones), if there is one."""
    for m in range(1, _MAX_DENOMINATOR + 1):
        scaled = d * m
        rounded = np.rint(scaled)
        if np.all(np.abs(scaled - rounded) < 1e-7):
            return rounded.astype(np.int64)
    return None


def sign_flip_exact(d: np.ndarray) -> float | None:
    """Exact two-sided sign-flip p-value for mean(d) = 0, or None when it would be too expensive.

    Builds the full null distribution of the sum by dynamic programming, which needs the
    differences to share a small common denominator."""
    ints = _as_integers(np.asarray(d, dtype=float))
    if ints is None:
        return None
    steps = np.abs(ints[ints != 0])
    total = int(steps.sum())
    if len(steps) * (total + 1) > _MAX_EXACT_WORK:
        return None
    # With random signs, sum = 2 * (total of the positive picks) - total.
    prob = np.zeros(total + 1)
    prob[0] = 1.0
    reach = 0
    for s in map(int, steps):
        nxt = prob[: reach + s + 1] * 0.5
        nxt[s:] += prob[: reach + 1] * 0.5
        reach += s
        prob[: reach + 1] = nxt
    sums = 2 * np.arange(total + 1) - total
    return float(min(1.0, prob[np.abs(sums) >= abs(int(ints.sum()))].sum()))


def _blocks(n_resamples: int, n: int) -> list[int]:
    """Split resamples into blocks so that memory stays bounded for large runs."""
    size = max(1, _BLOCK_CELLS // n)
    return [min(size, n_resamples - i) for i in range(0, n_resamples, size)]


def paired_compare(
    a: np.ndarray, b: np.ndarray, *, n_resamples: int = 10_000, confidence: float = 0.95, seed: int = 0
) -> PairedResult:
    """Interval and p-value for the mean paired difference b - a, one value per sample.

    0/1 scores get an exact McNemar test and a Newcombe interval. Other scores get a sign-flip
    permutation test (exact when feasible) and a percentile-bootstrap interval."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of equal length")
    n = len(a)
    if n == 0:
        raise ValueError("no paired samples to compare")
    d = b - a
    delta = float(d.mean())
    binary = bool(np.isin(a, (0.0, 1.0)).all() and np.isin(b, (0.0, 1.0)).all())
    b_better, a_better = int(np.sum(d > 1e-12)), int(np.sum(d < -1e-12))

    if binary:
        both = int(np.sum((a == 1) & (b == 1)))
        lo, hi = newcombe_paired(both, a_better, b_better, n - both - a_better - b_better, confidence)
        p, ci_method, p_method = mcnemar_exact(a_better, b_better), "newcombe", "exact_mcnemar"
    else:
        rng = np.random.default_rng(seed)
        # bootstrap: resample sample indices (pairs stay together)
        boot = np.concatenate([d[rng.integers(0, n, size=(k, n))].mean(axis=1) for k in _blocks(n_resamples, n)])
        alpha = 1 - confidence
        lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
        ci_method, p_method = "bootstrap", "exact_sign_flip"
        exact = sign_flip_exact(d)
        if exact is not None:
            p = exact
        else:
            # permutation: under H0 each paired difference is equally likely to have either sign
            hits = 0
            for k in _blocks(n_resamples, n):
                signs = rng.choice(np.array([-1.0, 1.0]), size=(k, n))
                hits += int(np.sum(np.abs((signs * d).mean(axis=1)) >= abs(delta) - 1e-12))
            p, p_method = (hits + 1) / (n_resamples + 1), "monte_carlo_sign_flip"

    return PairedResult(
        n=n,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta=delta,
        ci_low=float(lo),
        ci_high=float(hi),
        ci_method=ci_method,
        confidence=confidence,
        se=float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        p_value=float(min(1.0, p)),
        p_method=p_method,
        b_better=b_better,
        a_better=a_better,
        ties=n - b_better - a_better,
    )


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values: compare each with alpha to control the chance of any false positive."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    out = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        out[i] = running
    return out
