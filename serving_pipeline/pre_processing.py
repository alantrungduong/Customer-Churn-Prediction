"""Input normalisation, validation and production logging for the serving API.

Single source of truth
----------------------
* Feature names, numeric domains and category domains come from
  ``churn_v2.config`` so the API, the training pipeline and the drift monitor
  share one schema.
* Category casing is normalised ONLY in :func:`normalise_category`. Both the
  request schema (``api/schemas.py``) and the Feast path call it, so values
  such as ``'male'`` become ``'Male'`` before they reach any encoder, and an
  unknown value raises ``ValueError`` (surfaced as HTTP 422), never a crash.
* Out-of-domain numbers are rejected, never clipped.
"""
from __future__ import annotations

import csv
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd

from churn_v2 import config as churn_config

logger = logging.getLogger(__name__)

NUMERIC_FEATURES = list(churn_config.NUMERIC_FEATURES)
CATEGORICAL_FEATURES = list(churn_config.CATEGORICAL_FEATURES)
CANONICAL_FEATURES = list(churn_config.RAW_FEATURES)
NUMERIC_DOMAINS = dict(churn_config.NUMERIC_DOMAINS)
CATEGORY_DOMAINS = {k: list(v) for k, v in churn_config.CATEGORY_DOMAINS.items()}

# Public request field name -> canonical feature name.
SCHEMA_TO_CANONICAL = {
    "Age": "age",
    "Tenure": "tenure_months",
    "Usage_Frequency": "usage_frequency",
    "Support_Calls": "support_calls",
    "Payment_Delay": "payment_delay_days",
    "Total_Spend": "total_spend",
    "Last_Interaction": "last_interaction_days",
    "Gender": "gender",
    "Subscription_Type": "subscription_type",
    "Contract_Length": "contract_length",
}

# Column order of the production log (header written once).
PRODUCTION_LOG_COLUMNS = [
    "timestamp",
    "customer_id",
    "endpoint",
    *CANONICAL_FEATURES,
    "probability_churn",
    "predicted_class",
    "threshold",
    "model_source",
    "model_version",
]


# --------------------------------------------------------------------------- categories
def normalise_category(feature: str, value: Any) -> str:
    """Return the canonical spelling of a categorical value.

    Matching is case- and whitespace-insensitive. Raises ``ValueError`` with
    the allowed values when the value is not in the domain.
    """
    allowed = CATEGORY_DOMAINS[feature]
    if not isinstance(value, str):
        raise ValueError(f"{feature} must be a string, one of {allowed}")
    key = value.strip().lower()
    for canonical in allowed:
        if canonical.lower() == key:
            return canonical
    raise ValueError(f"{feature}={value!r} is not a known category; allowed values: {allowed}")


def check_numeric(feature: str, value: Any) -> float:
    """Return ``value`` as float if inside the documented domain, else raise."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{feature} is required and must be a number")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{feature} must be a number, got {value!r}") from exc
    if num != num:  # NaN
        raise ValueError(f"{feature} must not be NaN")
    lo, hi = NUMERIC_DOMAINS[feature]
    if not (lo <= num <= hi):
        raise ValueError(f"{feature}={num} is outside the allowed range [{lo}, {hi}]")
    return num


def map_schema_to_preprocessing(data: Dict[str, Any]) -> Dict[str, Any]:
    """Map public field names (``Age``, ``Tenure`` ...) to canonical names.

    Keys that are already canonical are passed through. Unknown keys are dropped.
    """
    lower = {str(k).lower(): v for k, v in data.items()}
    mapped: Dict[str, Any] = {}
    for schema_key, canonical in SCHEMA_TO_CANONICAL.items():
        if schema_key in data:
            mapped[canonical] = data[schema_key]
        elif schema_key.lower() in lower:
            mapped[canonical] = lower[schema_key.lower()]
        elif canonical in data:
            mapped[canonical] = data[canonical]
    return mapped


def validate_and_normalise(mapped: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a canonical-name record and return a normalised copy.

    Raises ``ValueError`` listing every problem found.
    """
    errors = []
    out: Dict[str, Any] = {}
    missing = [f for f in CANONICAL_FEATURES if f not in mapped or mapped[f] is None]
    if missing:
        errors.append(f"missing required fields: {missing}")
    for f in NUMERIC_FEATURES:
        if f in missing:
            continue
        try:
            out[f] = check_numeric(f, mapped[f])
        except ValueError as exc:
            errors.append(str(exc))
    for f in CATEGORICAL_FEATURES:
        if f in missing:
            continue
        try:
            out[f] = normalise_category(f, mapped[f])
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("; ".join(errors))
    return out


def validate_input(data: Dict[str, Any]) -> tuple[bool, str]:
    """Backward-compatible wrapper returning ``(is_valid, error_message)``."""
    try:
        validate_and_normalise(map_schema_to_preprocessing(data))
    except ValueError as exc:
        return False, str(exc)
    return True, ""


# --------------------------------------------------------------------------- logging
_LOG_LOCK = threading.Lock()


def _ensure_log_file(path: Path) -> None:
    """Create the log with a header, or rotate a file with a different header.

    Older versions of this service wrote a different column layout (schema
    names, no timestamp). Appending new rows to such a file would silently
    misalign columns, so an incompatible file is renamed aside first.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), [])
        if header == PRODUCTION_LOG_COLUMNS:
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        legacy = path.with_name(f"{path.stem}.legacy-{stamp}{path.suffix}")
        os.replace(path, legacy)
        logger.warning("Production log %s had an incompatible header; moved to %s", path, legacy.name)
    with path.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(PRODUCTION_LOG_COLUMNS)


def log_predictions(
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    model_source: str,
    model_version: str,
    endpoint: str,
    path: Path,
    customer_ids: Optional[Iterable[Optional[str]]] = None,
) -> int:
    """Append one row per scored record to the production log.

    ``features`` holds canonical feature columns and ``predictions`` the
    output of ``ModelAdapter.predict_frame`` for the same rows (same order).
    Uses append mode and writes the header only when the file is new, so the
    cost is O(rows written), not O(file size). The in-process lock prevents
    interleaved writes between threads; with several worker *processes* use
    one log file per worker or an external sink.
    """
    if len(features) != len(predictions):
        raise ValueError("features and predictions must have the same number of rows")
    if len(features) == 0:
        return 0
    timestamp = datetime.now(timezone.utc).isoformat()
    ids = list(customer_ids) if customer_ids is not None else [None] * len(features)
    rows = pd.DataFrame(
        {
            "timestamp": timestamp,
            "customer_id": ids,
            "endpoint": endpoint,
            **{f: features[f].to_numpy() for f in CANONICAL_FEATURES},
            "probability_churn": predictions["probability_churn"].to_numpy(),
            "predicted_class": predictions["predicted_class"].to_numpy(),
            "threshold": predictions["threshold"].to_numpy(),
            "model_source": model_source,
            "model_version": model_version,
        }
    )[PRODUCTION_LOG_COLUMNS]
    with _LOG_LOCK:
        _ensure_log_file(path)
        rows.to_csv(path, mode="a", header=False, index=False)
    logger.info("Appended %d prediction rows to %s", len(rows), path)
    return len(rows)


def safe_log_predictions(*args, **kwargs) -> None:
    """Background-task wrapper: a logging failure must never fail a prediction."""
    try:
        log_predictions(*args, **kwargs)
    except Exception:  # pragma: no cover - defensive
        logger.exception("Failed to write production log")
