"""Feature selection transformers that live *inside* a model pipeline.

Because each selector is a step of the scikit-learn pipeline, it is re-fitted
on every training fold during cross-validation and never sees validation or
test rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import RFECV, SelectFromModel, SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop one feature of every pair with |Spearman rho| above ``threshold``.

    Among a correlated pair, the feature with the larger mean absolute
    correlation to all other features is dropped (greedy, deterministic).
    """

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        corr = X.corr(method="spearman").abs().fillna(0.0).to_numpy()
        np.fill_diagonal(corr, 0.0)
        keep = np.ones(X.shape[1], dtype=bool)
        mean_corr = corr.mean(axis=1)
        for i, j in zip(*np.where(np.triu(corr, 1) > self.threshold)):
            if keep[i] and keep[j]:
                keep[i if mean_corr[i] >= mean_corr[j] else j] = False
        self.support_ = keep
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return X.loc[:, self.support_]

    def get_support(self):
        return self.support_

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.support_]


def _mi(X, y, random_state=0):
    return mutual_info_classif(X, y, random_state=random_state)


def make_selector(method: str, k: int = 10, random_state: int = 0, n_jobs: int = 1):
    """Factory for selection steps. ``method`` in
    {none, variance, correlation, mutual_info, rfecv, l1, tree}.
    """
    if method == "none":
        return "passthrough"
    if method == "variance":
        return VarianceThreshold(threshold=1e-4)
    if method == "correlation":
        return CorrelationFilter(threshold=0.9)
    if method == "mutual_info":
        return SelectKBest(lambda X, y: _mi(X, y, random_state), k=k)
    if method == "rfecv":
        # scaler inside the wrapper: tree pipelines pass unscaled features
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return RFECV(
            Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, solver="lbfgs"))]),
            importance_getter="named_steps.lr.coef_",
            step=1,
            cv=StratifiedKFold(3, shuffle=True, random_state=random_state),
            scoring="roc_auc",
            min_features_to_select=3,
            n_jobs=n_jobs,
        )
    if method == "l1":
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return SelectFromModel(
            Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(penalty="l1", solver="liblinear", C=0.05, max_iter=2000, random_state=random_state))]),
            importance_getter="named_steps.lr.coef_",
        )
    if method == "tree":
        return SelectFromModel(
            ExtraTreesClassifier(n_estimators=200, max_depth=8, random_state=random_state, n_jobs=n_jobs),
            threshold="mean",
        )
    raise ValueError(method)


def selected_names(selector, input_names) -> list[str]:
    if selector == "passthrough":
        return list(input_names)
    mask = selector.get_support()
    return [n for n, m in zip(input_names, mask) if m]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def selection_stability(sets: list[set]) -> float:
    """Mean pairwise Jaccard similarity of selected feature sets across folds."""
    if len(sets) < 2:
        return 1.0
    vals = [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    return float(np.mean(vals))
