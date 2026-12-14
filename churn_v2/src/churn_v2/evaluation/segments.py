"""Segment-level performance and group fairness metrics with uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from churn_v2.evaluation.metrics import expected_calibration_error, threshold_metrics

AGE_EDGES = [17, 30, 45, 60, 200]
AGE_LABELS = ["18-30", "31-45", "46-60", "61+"]


def add_segments(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["seg_age"] = pd.cut(out["age"], AGE_EDGES, labels=AGE_LABELS).astype(str)
    out["seg_tenure"] = pd.cut(out["tenure_months"], [0, 12, 24, 36, 1000], labels=["<1y", "1-2y", "2-3y", "3y+"]).astype(str)
    out["seg_spend"] = pd.cut(out["total_spend"], [-1, 300, 600, 900, 1e9], labels=["<300", "300-600", "600-900", "900+"]).astype(str)
    out["seg_gender"] = out["gender"].astype(str)
    out["seg_contract"] = out["contract_length"].astype(str)
    out["seg_subscription"] = out["subscription_type"].astype(str)
    return out


SEGMENT_COLUMNS = ["seg_age", "seg_gender", "seg_contract", "seg_subscription", "seg_tenure", "seg_spend"]


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    den = 1 + z**2 / n
    c = (ph + z**2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / den
    return (c - h, c + h)


def segment_table(df: pd.DataFrame, y_col: str, p_col: str, threshold: float, min_n: int = 200) -> pd.DataFrame:
    """Per-segment metrics; segments with fewer than ``min_n`` rows are flagged."""
    seg = add_segments(df)
    rows = []
    for col in SEGMENT_COLUMNS:
        for val, g in seg.groupby(col, observed=True):
            y, p = g[y_col].to_numpy(), g[p_col].to_numpy()
            m = threshold_metrics(y, p, threshold)
            two = len(np.unique(y)) == 2
            pos = int(y.sum())
            rec_ci = _wilson(m["tp"], m["tp"] + m["fn"])
            fpr_ci = _wilson(m["fp"], m["fp"] + m["tn"])
            rows.append(
                {
                    "segment": col.replace("seg_", ""),
                    "value": val,
                    "n": len(g),
                    "n_positive": pos,
                    "prevalence": y.mean(),
                    "mean_predicted": p.mean(),
                    "roc_auc": roc_auc_score(y, p) if two else np.nan,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "recall_ci_low": rec_ci[0],
                    "recall_ci_high": rec_ci[1],
                    "fpr": m["fpr"],
                    "fpr_ci_low": fpr_ci[0],
                    "fpr_ci_high": fpr_ci[1],
                    "fnr": m["fnr"],
                    "positive_rate": m["positive_rate"],
                    "ece": expected_calibration_error(y, p) if len(y) >= 50 else np.nan,
                    "small_sample": len(g) < min_n,
                }
            )
    return pd.DataFrame(rows)


def fairness_summary(seg: pd.DataFrame, segment: str) -> dict:
    """Group-fairness gaps for one attribute (max - min across groups).

    * demographic parity difference : gap in positive (flagged) rate
    * equal opportunity difference  : gap in TPR (recall)
    * equalized odds difference     : max(TPR gap, FPR gap)

    These are descriptive diagnostics, not a legal compliance assessment.
    """
    g = seg[(seg["segment"] == segment) & (~seg["small_sample"])]
    if len(g) < 2:
        return {"segment": segment, "groups": int(len(g)), "note": "insufficient groups with adequate sample size"}
    tpr_gap = g["recall"].max() - g["recall"].min()
    fpr_gap = g["fpr"].max() - g["fpr"].min()
    return {
        "segment": segment,
        "groups": int(len(g)),
        "demographic_parity_difference": float(g["positive_rate"].max() - g["positive_rate"].min()),
        "equal_opportunity_difference": float(tpr_gap),
        "equalized_odds_difference": float(max(tpr_gap, fpr_gap)),
        "auc_gap": float(g["roc_auc"].max() - g["roc_auc"].min()),
        "ece_max": float(g["ece"].max()),
        "min_group_n": int(g["n"].min()),
        # CIs of the extreme groups overlap -> gap not distinguishable from noise
        "tpr_gap_ci_overlap": bool(g["recall_ci_high"].min() >= g["recall_ci_low"].max()),
    }
