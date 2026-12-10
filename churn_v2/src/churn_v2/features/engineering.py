"""Stateless feature engineering, implemented as a scikit-learn transformer.

All engineered features are row-wise functions of raw inputs, so they cannot
leak information across rows or splits. Binning uses *fixed, documented*
edges rather than quantiles of the full data (quantile edges would have to be
learnt on training data only).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_NUMERIC = [
    "tenure_age_ratio",
    "spend_per_usage",
    "support_calls_per_tenure",
    "avg_monthly_spend",
    "log_total_spend",
    "calls_x_delay",
    "engagement_recency",
]
ENGINEERED_CATEGORICAL = ["tenure_group", "spend_group"]
TENURE_EDGES = [0, 12, 24, 36, np.inf]
# labels avoid characters such as "<", "[" that some libraries reject in feature names
TENURE_LABELS = ["lt1y", "1to2y", "2to3y", "3yplus"]
SPEND_EDGES = [-np.inf, 300, 600, 900, np.inf]
SPEND_LABELS = ["lt300", "300to600", "600to900", "900plus"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds ratio, log, interaction and fixed-edge binned features.

    Parameters
    ----------
    enabled : bool
        When False the transformer is the identity (used for ablations).
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if not self.enabled:
            return X
        tenure = X["tenure_months"].astype(float)
        usage = X["usage_frequency"].astype(float)
        spend = X["total_spend"].astype(float)
        X["tenure_age_ratio"] = tenure / np.maximum(X["age"].astype(float), 1.0)
        X["spend_per_usage"] = spend / np.maximum(usage, 1.0)
        X["support_calls_per_tenure"] = X["support_calls"].astype(float) / np.maximum(tenure, 1.0)
        X["avg_monthly_spend"] = spend / np.maximum(tenure, 1.0)
        X["log_total_spend"] = np.log1p(np.maximum(spend, 0.0))
        X["calls_x_delay"] = X["support_calls"].astype(float) * X["payment_delay_days"].astype(float)
        X["engagement_recency"] = usage / np.maximum(X["last_interaction_days"].astype(float), 1.0)
        X["tenure_group"] = pd.cut(tenure, TENURE_EDGES, labels=TENURE_LABELS, right=True).astype(object)
        X["spend_group"] = pd.cut(spend, SPEND_EDGES, labels=SPEND_LABELS, right=True).astype(object)
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features if input_features is not None else self.feature_names_in_)
        if not self.enabled:
            return np.asarray(base, dtype=object)
        return np.asarray(base + ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL, dtype=object)
