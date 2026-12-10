"""Bootstrap confidence intervals and paired model comparison."""
from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(
    y,
    p,
    metric: Callable,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    stratified: bool = True,
) -> dict:
    """Percentile bootstrap CI of ``metric(y, p)`` (stratified by class)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        if stratified and len(pos) and len(neg):
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        else:
            idx = rng.integers(0, len(y), len(y))
        stats[b] = metric(y[idx], p[idx])
    stats = stats[np.isfinite(stats)]
    return {
        "estimate": float(metric(y, p)),
        "ci_low": float(np.quantile(stats, alpha / 2)),
        "ci_high": float(np.quantile(stats, 1 - alpha / 2)),
        "std": float(stats.std(ddof=1)),
        "n_boot": int(len(stats)),
    }


def paired_bootstrap_diff(
    y,
    p_a,
    p_b,
    metric: Callable,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """CI of metric(B) - metric(A) on the same resampled rows.

    The difference is called significant when the CI excludes 0. The
    reported p-value is a two-sided bootstrap proportion (approximate).
    """
    y = np.asarray(y).astype(int)
    p_a, p_b = np.asarray(p_a, float), np.asarray(p_b, float)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d[b] = metric(y[idx], p_b[idx]) - metric(y[idx], p_a[idx])
    est = metric(y, p_b) - metric(y, p_a)
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    p_val = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {
        "diff": float(est),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value_approx": float(min(p_val, 1.0)),
        "significant": bool(lo > 0 or hi < 0),
    }
