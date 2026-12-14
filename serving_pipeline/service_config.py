"""Runtime configuration for the serving service.

Every value is read from the environment *at call time* (not at import time)
so the same code runs in Docker, locally and in tests without hard-coded
absolute paths. Relative paths are resolved against the service root (the
directory containing this file, ``/app`` inside the container).

Environment variables
---------------------
CHURN_V2_BUNDLE_PATH  Path to a churn_v2 ``ModelBundle`` (joblib). Preferred
                      model source when set.
MODEL_URI             MLflow pyfunc URI, used only when CHURN_V2_BUNDLE_PATH is
                      not set (legacy fallback).
PRODUCTION_LOG_PATH   CSV file that receives one row per scored record.
                      Default ``api/data/production.csv``. The drift endpoint
                      reads the same path, so logging and monitoring can never
                      point at different files.
REFERENCE_DATA_PATH   Reference (training-time) data for drift monitoring.
                      Default ``api/data/reference_data.csv``.
MAX_BATCH_SIZE        Maximum number of records accepted by /predict/batch.
                      Default 1000. This is a configured request-size limit,
                      NOT a measured throughput figure.
"""
from __future__ import annotations

import os
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parent

DEFAULT_PRODUCTION_LOG_PATH = "api/data/production.csv"
DEFAULT_REFERENCE_DATA_PATH = "api/data/reference_data.csv"
DEFAULT_MAX_BATCH_SIZE = 1000


def resolve_service_path(value: str | os.PathLike) -> Path:
    """Resolve ``value`` relative to the service root unless it is absolute."""
    p = Path(value)
    if not p.is_absolute():
        p = SERVICE_ROOT / p
    return p.resolve()


def production_log_path() -> Path:
    return resolve_service_path(os.getenv("PRODUCTION_LOG_PATH") or DEFAULT_PRODUCTION_LOG_PATH)


def reference_data_path() -> Path:
    return resolve_service_path(os.getenv("REFERENCE_DATA_PATH") or DEFAULT_REFERENCE_DATA_PATH)


def bundle_path() -> Path | None:
    value = os.getenv("CHURN_V2_BUNDLE_PATH")
    return resolve_service_path(value) if value else None


def mlflow_model_uri() -> str | None:
    return os.getenv("MODEL_URI") or None


def max_batch_size() -> int:
    raw = os.getenv("MAX_BATCH_SIZE")
    if raw is None or raw.strip() == "":
        return DEFAULT_MAX_BATCH_SIZE
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"MAX_BATCH_SIZE must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"MAX_BATCH_SIZE must be a positive integer, got {value}")
    return value
