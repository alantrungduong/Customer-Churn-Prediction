"""Drift monitoring helpers for the serving API.

The JSON drift report is computed with ``churn_v2.monitoring.drift.drift_report``
(PSI/CSI per feature + KS / chi-square tests with Bonferroni adjustment, and
prediction-score PSI when both datasets carry ``probability_churn``).
Evidently is used only for the optional HTML view and is not a hard dependency.
"""
from __future__ import annotations

import logging
import math
import os
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from churn_v2 import config as churn_config
from churn_v2.monitoring.drift import drift_report

logger = logging.getLogger(__name__)

FEATURES = list(churn_config.RAW_FEATURES)
SCORE_COLUMN = "probability_churn"


def load_reference_data(file_path: str | os.PathLike) -> pd.DataFrame:
    """Load reference (training-time) data for drift monitoring."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference data not found ({path.name}); set REFERENCE_DATA_PATH")
    df = pd.read_csv(path)
    logger.info("Loaded reference data: %s", df.shape)
    return df


def load_current_data(file_path: str | os.PathLike, days: int = 30) -> pd.DataFrame:
    """Load the production log, keeping rows from the last ``days`` days (UTC)."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Production log not found ({path.name}); no predictions logged yet?")
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        if ts.notna().any():
            cutoff = pd.Timestamp.now(tz="UTC") - timedelta(days=days)
            df = df[ts >= cutoff]
    if len(df) == 0:
        raise ValueError(f"No production data available for drift analysis in the last {days} days")
    return df


def _json_safe(value: Any) -> Any:
    """Convert numpy / NaN values so the result serialises as strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return value


def compute_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame, alpha: float = 0.01) -> Dict[str, Any]:
    """Run churn_v2's drift report on the canonical features.

    Raises ``ValueError`` if either dataset lacks canonical feature columns.
    """
    for name, df in (("reference", reference_df), ("current", current_df)):
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"{name} data is missing canonical feature columns: {missing}")
    use_score = SCORE_COLUMN in reference_df.columns and SCORE_COLUMN in current_df.columns
    report = drift_report(
        reference_df[FEATURES],
        current_df[FEATURES],
        ref_score=reference_df[SCORE_COLUMN].to_numpy(float) if use_score else None,
        cur_score=current_df[SCORE_COLUMN].to_numpy(float) if use_score else None,
        features=FEATURES,
        alpha=alpha,
    )
    out = {k: v for k, v in report.items() if k != "features"}
    out["features"] = report["features"].to_dict(orient="records")
    out["alpha"] = alpha
    return _json_safe(out)


def render_evidently_html(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> str:
    """Optional Evidently HTML report. Raises ImportError if Evidently is absent."""
    from evidently.metric_preset import DataDriftPreset  # optional dependency
    from evidently.report import Report

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df[FEATURES], current_data=current_df[FEATURES])
    fd, tmp = tempfile.mkstemp(suffix=".html")
    os.close(fd)
    try:
        report.save_html(tmp)
        return Path(tmp).read_text(encoding="utf-8")
    finally:
        Path(tmp).unlink(missing_ok=True)
