"""Stress-test scenarios applied to a validation frame.

Each scenario returns a perturbed copy of the input. The harness scores the
bundle on every scenario and records performance, PSI of the score and
whether inference failed loudly (preferred) or silently.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from churn_v2 import config


def _missing(df, frac, cols, rng):
    out = df.copy()
    for c in cols:
        m = rng.random(len(out)) < frac
        out.loc[m, c] = np.nan
    return out


def scenarios(seed: int = 0) -> dict[str, Callable[[pd.DataFrame], pd.DataFrame]]:
    rng = np.random.default_rng(seed)
    num = config.NUMERIC_FEATURES
    return {
        "baseline": lambda d: d.copy(),
        "missing_10pct_all_numeric": lambda d: _missing(d, 0.10, num, rng),
        "missing_50pct_support_calls": lambda d: _missing(d, 0.50, ["support_calls"], rng),
        "feature_absent_payment_delay": lambda d: d.assign(payment_delay_days=np.nan),
        "shift_support_calls_+2": lambda d: d.assign(support_calls=np.clip(d["support_calls"] + 2, 0, 10)),
        "shift_payment_delay_x1.5": lambda d: d.assign(payment_delay_days=np.clip(d["payment_delay_days"] * 1.5, 0, 30)),
        "outliers_total_spend_x10_5pct": lambda d: d.assign(
            total_spend=np.where(rng.random(len(d)) < 0.05, d["total_spend"] * 10, d["total_spend"])
        ),
        "population_shift_monthly_only": lambda d: d[d["contract_length"] == "Monthly"].copy(),
        "population_shift_long_tenure": lambda d: d[d["tenure_months"] > 36].copy(),
        "unknown_category_subscription": lambda d: d.assign(subscription_type="Enterprise"),
        "corruption_shuffled_usage": lambda d: d.assign(usage_frequency=rng.permutation(d["usage_frequency"].to_numpy())),
    }


def prevalence_resample(df: pd.DataFrame, target_prevalence: float, seed: int = 0) -> pd.DataFrame:
    """Down-sample one class to reach a target prevalence (label-shift scenario)."""
    rng = np.random.default_rng(seed)
    pos, neg = df[df[config.TARGET] == 1], df[df[config.TARGET] == 0]
    cur = len(pos) / len(df)
    if target_prevalence < cur:
        n_pos = int(target_prevalence * len(neg) / (1 - target_prevalence))
        pos = pos.iloc[rng.choice(len(pos), n_pos, replace=False)]
    else:
        n_neg = int(len(pos) * (1 - target_prevalence) / target_prevalence)
        neg = neg.iloc[rng.choice(len(neg), n_neg, replace=False)]
    return pd.concat([pos, neg]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
