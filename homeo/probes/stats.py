"""Statistical helpers required by Spec Part 6 (Evaluation protocol).

- Exact Clopper-Pearson confidence intervals for binomial proportions.
- Non-parametric bootstrap confidence intervals for means and mean differences.
- Hedges' g (bias-corrected Cohen's d) effect size.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

import numpy as np
from scipy.stats import beta as beta_dist


@dataclass(frozen=True)
class ConfidenceInterval:
    estimate: float
    low: float
    high: float
    level: float
    n: int

    def to_dict(self) -> dict:
        return asdict(self)


def clopper_pearson_ci(
    successes: int,
    n: int,
    level: float = 0.95,
) -> ConfidenceInterval:
    """Exact Clopper-Pearson CI for a binomial proportion."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0 <= successes <= n):
        raise ValueError(f"successes ({successes}) must be in [0, {n}]")
    alpha = 1.0 - level
    low = 0.0 if successes == 0 else float(beta_dist.ppf(alpha / 2.0, successes, n - successes + 1))
    high = 1.0 if successes == n else float(beta_dist.ppf(1.0 - alpha / 2.0, successes + 1, n - successes))
    return ConfidenceInterval(
        estimate=float(successes) / float(n),
        low=low,
        high=high,
        level=level,
        n=n,
    )


def bootstrap_mean_ci(
    values: np.ndarray,
    level: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 0,
) -> ConfidenceInterval:
    """Percentile bootstrap CI for the sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    est = float(np.mean(arr))
    if arr.size == 1:
        return ConfidenceInterval(estimate=est, low=est, high=est, level=level, n=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    alpha = 1.0 - level
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return ConfidenceInterval(
        estimate=est,
        low=float(low),
        high=float(high),
        level=level,
        n=int(arr.size),
    )


def bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    level: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 0,
) -> ConfidenceInterval:
    """Percentile bootstrap CI for mean(a) - mean(b)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.size == 0 or arr_b.size == 0:
        raise ValueError("Both arrays must be non-empty")
    est = float(np.mean(arr_a) - np.mean(arr_b))
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, arr_a.size, size=(n_resamples, arr_a.size))
    ib = rng.integers(0, arr_b.size, size=(n_resamples, arr_b.size))
    diffs = np.mean(arr_a[ia], axis=1) - np.mean(arr_b[ib], axis=1)
    alpha = 1.0 - level
    low, high = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return ConfidenceInterval(
        estimate=est,
        low=float(low),
        high=float(high),
        level=level,
        n=int(min(arr_a.size, arr_b.size)),
    )


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Bias-corrected standardised mean difference (Hedges' g) for (a - b)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    n1, n2 = arr_a.size, arr_b.size
    if n1 < 2 or n2 < 2:
        return 0.0
    s1 = float(np.var(arr_a, ddof=1))
    s2 = float(np.var(arr_b, ddof=1))
    sp = float(np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2)))
    if sp < 1e-12:
        return 0.0
    d = float(np.mean(arr_a) - np.mean(arr_b)) / sp
    df = n1 + n2 - 2
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    return float(d * j)


def summarize_paired_comparison(
    candidate: np.ndarray,
    baseline: np.ndarray,
    level: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 0,
) -> Tuple[ConfidenceInterval, float]:
    """Return (bootstrap_diff_ci(candidate - baseline), hedges_g)."""
    ci = bootstrap_diff_ci(candidate, baseline, level=level, n_resamples=n_resamples, seed=seed)
    g = hedges_g(candidate, baseline)
    return ci, g
