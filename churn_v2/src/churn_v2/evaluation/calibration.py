"""Probability calibration fitted on an independent calibration split.

The calibrator maps the *uncalibrated positive-class probability* of a fitted
model to a calibrated probability. It is fitted only on the calibration split
(never on training, validation-for-selection or test rows).
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class ProbabilityCalibrator:
    """``method`` in {none, sigmoid, isotonic}.

    * sigmoid  - Platt scaling on the logit of the raw probability
    * isotonic - monotone non-parametric mapping (needs more data, can overfit)
    """

    def __init__(self, method: str = "none"):
        if method not in {"none", "sigmoid", "isotonic"}:
            raise ValueError(method)
        self.method = method
        self.model_ = None

    def fit(self, p_raw, y):
        p_raw = np.asarray(p_raw, float)
        y = np.asarray(y).astype(int)
        if self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_raw).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_raw, y)
        self.n_fit_ = int(len(y))
        return self

    def transform(self, p_raw):
        p_raw = np.asarray(p_raw, float)
        if self.method == "none":
            out = p_raw
        elif self.method == "sigmoid":
            out = self.model_.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1]
        else:
            out = self.model_.predict(p_raw)
        return np.clip(out, 0.0, 1.0)

    def __repr__(self):
        return f"ProbabilityCalibrator(method={self.method!r})"
