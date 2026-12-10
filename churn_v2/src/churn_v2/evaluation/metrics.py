"""Evaluation metrics for binary probability models.

Conventions
-----------
* ``y`` is 0/1 with 1 = churn (positive class).
* ``p`` is the predicted probability of the positive class, P(churn = 1 | x).
* Threshold-dependent metrics use ``p >= threshold``.

Note on KS: :func:`ks_discrimination` is the *model discrimination* KS
statistic, max_t |F1(t) - F0(t)| between score distributions of churners and
non-churners (equivalently max(TPR - FPR)). It is different from the KS
*two-sample test* used for distribution drift in :mod:`churn_v2.monitoring`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

EPS = 1e-15


def _check(y, p):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y and p must have the same shape")
    if np.any((p < 0) | (p > 1)) or not np.isfinite(p).all():
        raise ValueError("probabilities must be finite and in [0, 1]")
    return y, p


def ks_discrimination(y, p) -> float:
    y, p = _check(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def gini(y, p) -> float:
    return 2.0 * roc_auc_score(y, p) - 1.0


def expected_calibration_error(y, p, n_bins: int = 10, strategy: str = "quantile") -> float:
    """ECE = sum_b (n_b / n) * |mean(y_b) - mean(p_b)|."""
    y, p = _check(y, p)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def calibration_intercept_slope(y, p) -> tuple[float, float]:
    """Logistic recalibration: logit(P(y=1)) = a + b * logit(p).

    A perfectly calibrated model has intercept a = 0 and slope b = 1. Slope < 1
    indicates over-confident (too extreme) probabilities.
    """
    from sklearn.linear_model import LogisticRegression

    y, p = _check(y, p)
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def threshold_metrics(y, p, threshold: float = 0.5) -> dict:
    y, p = _check(y, p)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, yhat),
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "f1": f1_score(y, yhat, zero_division=0),
        "mcc": matthews_corrcoef(y, yhat) if len(np.unique(yhat)) > 1 or len(np.unique(y)) > 1 else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "fnr": fn / (fn + tp) if (fn + tp) else float("nan"),
        "positive_rate": yhat.mean(),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def probability_metrics(y, p) -> dict:
    y, p = _check(y, p)
    out = {"n": int(len(y)), "prevalence": float(y.mean()), "mean_predicted": float(p.mean())}
    if len(np.unique(y)) == 2:
        out.update(
            roc_auc=roc_auc_score(y, p),
            gini=gini(y, p),
            ks=ks_discrimination(y, p),
            pr_auc=average_precision_score(y, p),
        )
    else:
        out.update(roc_auc=np.nan, gini=np.nan, ks=np.nan, pr_auc=np.nan)
    pc = np.clip(p, EPS, 1 - EPS)
    out.update(
        log_loss=log_loss(y, pc, labels=[0, 1]),
        brier=brier_score_loss(y, p),
        ece=expected_calibration_error(y, p),
    )
    a, b = calibration_intercept_slope(y, p)
    out.update(calibration_intercept=a, calibration_slope=b)
    return out


def full_report(y, p, threshold: float = 0.5) -> dict:
    out = probability_metrics(y, p)
    out.update({k: v for k, v in threshold_metrics(y, p, threshold).items()})
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in out.items()}


def decile_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Lift / cumulative-gains table, deciles ordered by descending score."""
    y, p = _check(y, p)
    df = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False, kind="mergesort").reset_index(drop=True)
    df["decile"] = (np.arange(len(df)) * n_bins // len(df)) + 1
    g = df.groupby("decile").agg(n=("y", "size"), churners=("y", "sum"), min_score=("p", "min"), max_score=("p", "max"), mean_score=("p", "mean"))
    base = y.mean()
    g["churn_rate"] = g["churners"] / g["n"]
    g["lift"] = g["churn_rate"] / base if base > 0 else np.nan
    g["cum_churners"] = g["churners"].cumsum()
    g["cum_gain"] = g["cum_churners"] / max(y.sum(), 1)
    g["cum_population"] = g["n"].cumsum() / len(df)
    g["cum_lift"] = g["cum_gain"] / g["cum_population"]
    return g.reset_index()


def reliability_table(y, p, n_bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    y, p = _check(y, p)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            rows.append({"bin": b, "n": int(m.sum()), "mean_predicted": p[m].mean(), "observed_rate": y[m].mean()})
    return pd.DataFrame(rows)
