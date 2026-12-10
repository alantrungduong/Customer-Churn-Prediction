"""Model loading behind a single adapter interface.

Two sources are supported, selected from the environment at load time:

1. ``CHURN_V2_BUNDLE_PATH`` set  -> churn_v2 ``ModelBundle`` (preferred).
2. otherwise ``MODEL_URI``       -> legacy MLflow pyfunc model (fallback).

Both adapters expose ``predict_frame(df) -> DataFrame`` with the columns
``probability_churn_raw``, ``probability_churn`` (P(churn = 1)),
``predicted_class``, ``confidence`` (probability of the predicted class) and
``threshold``, plus ``source`` / ``version`` attributes for the API response.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from churn_v2 import config as churn_config
from churn_v2.serving.bundle import InferenceInputError, ModelBundle

import service_config

logger = logging.getLogger(__name__)

PREDICT_COLUMNS = ["probability_churn_raw", "probability_churn", "predicted_class", "confidence", "threshold"]

# Marker set by the fixed legacy trainer wrapper (model_pipeline
# BinaryClassifierWrapper). Models trained before the fix returned
# max(p, 1 - p) as "probability" and must not be served as P(churn).
POSITIVE_CLASS_SEMANTICS = "positive_class"


class ModelNotReadyError(RuntimeError):
    """No model is loaded (missing configuration or load failure)."""


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class BundleModelAdapter:
    source = "churn_v2_bundle"

    def __init__(self, bundle: ModelBundle, version: str):
        self.bundle = bundle
        self.version = version
        self.features = list(bundle.features)
        self.threshold = float(bundle.threshold)

    @classmethod
    def from_path(cls, path: Path) -> "BundleModelAdapter":
        if not path.is_file():
            raise FileNotFoundError(f"CHURN_V2_BUNDLE_PATH does not exist: {path}")
        bundle = ModelBundle.load(path)
        meta = getattr(bundle, "metadata", {}) or {}
        version = str(meta.get("model_version") or meta.get("version") or f"sha256:{_sha256(path)[:12]}")
        return cls(bundle, version)

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.bundle.predict_frame(df)[PREDICT_COLUMNS]


class MlflowModelAdapter:
    """Adapter for pyfunc models logged by ``model_pipeline`` (legacy path).

    Probability comes from ``predict(..., params={"return_probs": True})``,
    which after the trainer fix returns P(churn = 1). No calibrator exists on
    this path, so ``probability_churn_raw == probability_churn`` and the
    threshold is the trainer's fixed 0.5.
    """

    source = "mlflow_pyfunc"
    threshold = 0.5

    def __init__(self, model, version: str):
        self.model = model
        self.version = version
        self.features = list(churn_config.RAW_FEATURES)

    @classmethod
    def from_uri(cls, model_uri: str) -> "MlflowModelAdapter":
        import mlflow  # heavy import, only needed on this path

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        model = mlflow.pyfunc.load_model(model_uri)
        try:
            wrapper = model.unwrap_python_model()
        except Exception as exc:  # not a python_model flavour
            raise RuntimeError(f"{model_uri} is not a model_pipeline pyfunc wrapper: {exc}") from exc
        if getattr(wrapper, "probability_semantics", None) != POSITIVE_CLASS_SEMANTICS:
            raise RuntimeError(
                f"{model_uri} was trained with the legacy wrapper whose 'probability' is max(p, 1-p), "
                "not P(churn). Retrain with the fixed model_pipeline or set CHURN_V2_BUNDLE_PATH."
            )
        run_id = getattr(getattr(model, "metadata", None), "run_id", None)
        version = f"{model_uri} (run {run_id})" if run_id else model_uri
        return cls(model, version)

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise InferenceInputError(f"missing feature columns: {missing}")
        X = df[self.features].copy()
        for c in churn_config.NUMERIC_FEATURES:
            vals = pd.to_numeric(X[c], errors="coerce")
            if vals.isna().any():
                raise InferenceInputError(f"{c}: missing or non-numeric values")
            X[c] = vals.astype(float)
        p =np.asarray(self.model.predict(X, params={"return_probs": True}), dtype=float).reshape(-1)
        if len(p) != len(X) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise RuntimeError("MLflow model produced invalid probabilities")
        cls_ = (p >= self.threshold).astype(int)
        return pd.DataFrame(
            {
                "probability_churn_raw": p,
                "probability_churn": p,
                "predicted_class": cls_,
                "confidence": np.where(cls_ == 1, p, 1 - p),
                "threshold": self.threshold,
            },
            index=df.index,
        )


def load_model_adapter():
    """Load the configured model. Bundle path wins over MLflow URI."""
    bpath = service_config.bundle_path()
    if bpath is not None:
        logger.info("Loading churn_v2 ModelBundle from %s", bpath)
        return BundleModelAdapter.from_path(bpath)
    uri = service_config.mlflow_model_uri()
    if uri:
        logger.info("CHURN_V2_BUNDLE_PATH not set; loading MLflow model %s", uri)
        return MlflowModelAdapter.from_uri(uri)
    raise ModelNotReadyError("No model configured: set CHURN_V2_BUNDLE_PATH (preferred) or MODEL_URI")


# --------------------------------------------------------------------------- cache
_lock = threading.Lock()
_adapter = None
_last_error: Optional[str] = None


def get_model_adapter(load_if_missing: bool = True):
    """Return the cached adapter, loading it on first use.

    Raises ``ModelNotReadyError`` if no model is (or can be) loaded. A failed
    load is retried on the next call, so a model published after start-up is
    picked up without a restart.
    """
    global _adapter, _last_error
    if _adapter is not None:
        return _adapter
    if not load_if_missing:
        raise ModelNotReadyError(_last_error or "model not loaded yet")
    with _lock:
        if _adapter is None:
            try:
                _adapter = load_model_adapter()
                _last_error = None
                logger.info("Model ready: source=%s version=%s", _adapter.source, _adapter.version)
            except ModelNotReadyError as exc:
                _last_error = str(exc)
                raise
            except Exception as exc:
                _last_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Model loading failed")
                raise ModelNotReadyError(_last_error) from exc
    return _adapter


def model_status() -> dict:
    """Current state without triggering a load (used by liveness)."""
    if _adapter is not None:
        return {"loaded": True, "model_source": _adapter.source, "model_version": _adapter.version}
    return {"loaded": False, "reason": _last_error or "model not loaded yet"}


def reset_model_cache() -> None:
    global _adapter, _last_error
    with _lock:
        _adapter = None
        _last_error = None


def load_model(model_uri: str):
    """Backward-compatible helper: load a raw MLflow pyfunc model."""
    import mlflow

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    return mlflow.pyfunc.load_model(model_uri)
