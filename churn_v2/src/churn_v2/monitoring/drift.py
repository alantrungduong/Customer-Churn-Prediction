"""Distribution drift tests and a combined monitoring report.

Terminology used throughout the project:

* **Data drift**        - P(X) changes (tested here per feature).
* **Prediction drift**  - distribution of the model score changes.
* **Concept drift**     - P(y | X) changes. Detectable only with (delayed)
  ground-truth labels; this module reports performance degradation when
  labels are supplied and never claims concept drift without them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from churn_v2 import config
from churn_v2.evaluation.metrics import probability_metrics
from churn_v2.monitoring.psi import StabilityMonitor


def ks_test(ref: pd.Series, cur: pd.Series) -> dict:
    r, c = pd.to_numeric(ref, errors="coerce").dropna(), pd.to_numeric(cur, errors="coerce").dropna()
    res = stats.ks_2samp(r, c)
    return {"test": "ks_2samp", "statistic": float(res.statistic), "p_value": float(res.pvalue)}


def chi2_test(ref: pd.Series, cur: pd.Series) -> dict:
    levels = sorted(set(ref.dropna().astype(str)) | set(cur.dropna().astype(str)))
    table = np.array([[int((ref.astype(str) == l).sum()) for l in levels], [int((cur.astype(str) == l).sum()) for l in levels]])
    table = table[:, table.sum(axis=0) > 0]
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.sum()
    cramers_v = np.sqrt(chi2 / (n * max(min(table.shape) - 1, 1)))
    return {"test": "chi2", "statistic": float(chi2), "p_value": float(p), "cramers_v": float(cramers_v)}


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    ref_score: np.ndarray | None = None,
    cur_score: np.ndarray | None = None,
    y_ref: np.ndarray | None = None,
    y_cur: np.ndarray | None = None,
    features: list[str] | None = None,
    alpha: float = 0.01,
    psi_moderate: float = 0.10,
    psi_major: float = 0.25,
) -> dict:
    """Per-feature tests + PSI/CSI + missingness + optional performance.

    With large samples statistical tests flag tiny, practically irrelevant
    shifts, so the alert decision is based on PSI (effect size) and the test
    p-values are reported alongside, Bonferroni-adjusted.
    """
    features = features or config.RAW_FEATURES
    mon = StabilityMonitor(features, moderate=psi_moderate, major=psi_major).fit(reference, ref_score)
    stab = mon.report(current, cur_score).set_index("variable")
    rows = []
    m = len(features)
    for f in features:
        is_num = f in config.NUMERIC_FEATURES
        t = ks_test(reference[f], current[f]) if is_num else chi2_test(reference[f], current[f])
        rows.append(
            {
                "feature": f,
                **t,
                "p_value_bonferroni": min(t["p_value"] * m, 1.0),
                "test_significant": bool(min(t["p_value"] * m, 1.0) < alpha),
                "csi": float(stab.loc[f, "value"]),
                "csi_status": stab.loc[f, "status"],
                "missing_rate_ref": float(reference[f].isna().mean()),
                "missing_rate_cur": float(current[f].isna().mean()),
            }
        )
    feat = pd.DataFrame(rows)
    out: dict = {
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "features": feat,
        "n_features_major": int((feat["csi_status"] == "major").sum()),
        "n_features_moderate": int((feat["csi_status"] == "moderate").sum()),
    }
    if ref_score is not None and cur_score is not None:
        out["score_psi"] = float(stab.loc["__score__", "value"])
        out["score_psi_status"] = stab.loc["__score__", "status"]
        out["score_ks"] = ks_test(pd.Series(ref_score), pd.Series(cur_score))
    if y_cur is not None and cur_score is not None:
        cur_m = probability_metrics(y_cur, cur_score)
        out["performance_current"] = cur_m
        if y_ref is not None and ref_score is not None:
            ref_m = probability_metrics(y_ref, ref_score)
            out["performance_reference"] = ref_m
            out["auc_drop"] = float(ref_m["roc_auc"] - cur_m["roc_auc"])
    status = "ok"
    if out["n_features_moderate"] or out.get("score_psi_status") == "moderate":
        status = "warning"
    if out["n_features_major"] or out.get("score_psi_status") == "major" or out.get("auc_drop", 0) > 0.05:
        status = "alert"
    out["status"] = status
    out["recommendation"] = {
        "ok": "No action.",
        "warning": "Investigate shifted features; schedule challenger retraining evaluation.",
        "alert": "Retrain a challenger and run the full validation/promotion gate. Do not auto-promote.",
    }[status]
    return out
