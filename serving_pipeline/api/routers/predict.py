"""Prediction endpoints.

All endpoints score through the single model adapter in ``load_model.py`` and
return explicit probability semantics: ``probability_churn`` (P(churn = 1)),
``predicted_class``, ``confidence`` (probability of the predicted class),
``threshold`` and the model identity. A record that cannot be scored is
reported as an error; a negative prediction is never substituted.
"""
import logging
import os
import sys
from typing import Any, Dict, List

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Body, HTTPException
from pydantic import ValidationError

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import service_config  # noqa: E402
from churn_v2.serving.bundle import InferenceInputError  # noqa: E402
from load_model import ModelNotReadyError, get_model_adapter  # noqa: E402
from metrics import BATCH_SIZE, FEAST_LOOKUPS, PREDICTION_ERRORS, PREDICTIONS  # noqa: E402
from pre_processing import CANONICAL_FEATURES, safe_log_predictions, validate_and_normalise  # noqa: E402
from schemas import (  # noqa: E402
    BatchPredictionResponse,
    BatchRecordResult,
    BatchSummary,
    ChurnInput,
    ChurnPrediction,
    CustomerIdInput,
)

router = APIRouter(prefix="/predict", tags=["Prediction"])
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- helpers
def get_model():
    """Return the loaded model adapter (kept for backward compatibility)."""
    return get_model_adapter()


def _adapter_or_503(endpoint: str):
    try:
        return get_model_adapter()
    except ModelNotReadyError as exc:
        PREDICTION_ERRORS.labels(endpoint=endpoint, reason="model_not_ready").inc()
        raise HTTPException(status_code=503, detail=f"Model not ready: {exc}")


def _schedule_log(background_tasks: BackgroundTasks, adapter, features: pd.DataFrame, preds: pd.DataFrame, endpoint: str, customer_ids):
    background_tasks.add_task(
        safe_log_predictions,
        features[CANONICAL_FEATURES].reset_index(drop=True),
        preds.reset_index(drop=True),
        model_source=adapter.source,
        model_version=adapter.version,
        endpoint=endpoint,
        path=service_config.production_log_path(),
        customer_ids=list(customer_ids),
    )


def _single_response(adapter, row: pd.Series, customer_id=None) -> ChurnPrediction:
    return ChurnPrediction(
        probability_churn=float(row["probability_churn"]),
        predicted_class=int(row["predicted_class"]),
        confidence=float(row["confidence"]),
        threshold=float(row["threshold"]),
        model_source=adapter.source,
        model_version=adapter.version,
        customer_id=customer_id,
    )


def _score_single(canonical: Dict[str, Any], endpoint: str):
    adapter = _adapter_or_503(endpoint)
    df = pd.DataFrame([canonical], columns=CANONICAL_FEATURES)
    try:
        out = adapter.predict_frame(df)
    except InferenceInputError as exc:
        PREDICTION_ERRORS.labels(endpoint=endpoint, reason="validation").inc()
        raise HTTPException(status_code=422, detail=str(exc))
    row = out.iloc[0]
    PREDICTIONS.labels(endpoint=endpoint, result="churn" if int(row["predicted_class"]) == 1 else "no_churn").inc()
    return adapter, df, out, row


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        parts.append(f"{loc}: {err.get('msg')}" if loc else str(err.get("msg")))
    return "; ".join(parts)


def _normalize_gender(value):
    """Decode Feast's integer gender encoding (Male=1, Female=0); strings pass through.

    Casing of string values is normalised later by ``normalise_category``.
    """
    if isinstance(value, str) or value is None:
        return value
    try:
        code = int(float(value))
    except (TypeError, ValueError):
        return value
    return {1: "Male", 0: "Female"}.get(code, value)


def _get_customer_features(customer_id: str) -> pd.DataFrame:
    """Lazy import so the API starts (and tests run) without Feast/Redis."""
    try:
        from sample_retrieval import get_customer_features
    except (ImportError, EnvironmentError) as exc:
        raise HTTPException(status_code=503, detail=f"Feature store unavailable: {exc}")
    return get_customer_features(customer_id)


def _fetch_mapped_features_from_feast(customer_id: str) -> dict:
    """Fetch online features from Feast and validate/normalise them."""
    df = _get_customer_features(customer_id)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No online features found for customer_id={customer_id}")

    feature_row = df.iloc[0].to_dict()
    entity_value = feature_row.get("customer_id")
    if entity_value is None or pd.isna(entity_value):
        raise HTTPException(status_code=404, detail=f"Feast returned no entity row for customer_id={customer_id}")

    # Feast returns all-None features for an entity that was never materialised.
    if all(feature_row.get(k) is None for k in CANONICAL_FEATURES):
        raise HTTPException(
            status_code=404,
            detail=(
                f"No materialized features found for customer_id={customer_id}. "
                "Ensure the churn_feature_pipeline DAG has been run in Airflow "
                "(feast apply + feast materialize-incremental)."
            ),
        )
    mapped = {k: feature_row.get(k) for k in CANONICAL_FEATURES}
    mapped["gender"] = _normalize_gender(mapped["gender"])
    try:
        return validate_and_normalise(mapped)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid feature-store values for customer_id={customer_id}: {exc}")


# --------------------------------------------------------------------------- endpoints
@router.post("/", response_model=ChurnPrediction)
def predict_churn(data: ChurnInput, background_tasks: BackgroundTasks):
    """Predict churn for a single customer."""
    try:
        adapter, df, out, row = _score_single(data.to_canonical(), "single")
        _schedule_log(background_tasks, adapter, df, out, "single", [data.customer_id])
        return _single_response(adapter, row, data.customer_id)
    except HTTPException:
        raise
    except Exception as e:
        PREDICTION_ERRORS.labels(endpoint="single", reason="scoring").inc()
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@router.post("/by-customer-id", response_model=ChurnPrediction)
def predict_churn_by_customer_id(data: CustomerIdInput, background_tasks: BackgroundTasks):
    """Predict churn using online features fetched from Feast by customer_id."""
    try:
        customer_id = data.customer_id.strip()
        if not customer_id:
            raise HTTPException(status_code=422, detail="customer_id must not be empty")
        try:
            mapped = _fetch_mapped_features_from_feast(customer_id)
            FEAST_LOOKUPS.labels(status="success").inc()
        except HTTPException:
            FEAST_LOOKUPS.labels(status="error").inc()
            raise
        adapter, df, out, row = _score_single(mapped, "customer_id")
        _schedule_log(background_tasks, adapter, df, out, "customer_id", [customer_id])
        return _single_response(adapter, row, customer_id)
    except HTTPException:
        raise
    except Exception as e:
        PREDICTION_ERRORS.labels(endpoint="customer_id", reason="scoring").inc()
        logger.error(f"Feast-backed prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


def _score_isolating_errors(adapter, df: pd.DataFrame):
    """Score all rows in one vectorised call.

    Rows were already validated, so a batch-level InferenceInputError is
    unexpected; if it happens, rows are re-scored individually so the error
    is attributed to the offending record(s) instead of failing (or zeroing)
    the whole batch.
    """
    try:
        return adapter.predict_frame(df), {}
    except InferenceInputError:
        logger.warning("Vectorised batch scoring rejected input; isolating failing rows")
    outs, errors = [], {}
    for idx in df.index:
        try:
            outs.append(adapter.predict_frame(df.loc[[idx]]))
        except InferenceInputError as exc:
            errors[idx] = str(exc)
    return (pd.concat(outs) if outs else pd.DataFrame(columns=["probability_churn"])), errors


@router.post("/batch", response_model=BatchPredictionResponse)
def predict_batch(background_tasks: BackgroundTasks, data_list: List[Any] = Body(...)):
    """Batch prediction with record-level error reporting.

    * The request body is a JSON list of records with the same fields as
      ``POST /predict/``. Each record is validated independently; an invalid
      record gets ``status="error"`` and an ``error`` message, and does not
      affect the other records.
    * Valid records are scored in one vectorised call.
    * The maximum number of records is the configured ``MAX_BATCH_SIZE``
      (default 1000). It is a request-size limit, not a measured throughput.
    """
    limit = service_config.max_batch_size()
    if len(data_list) == 0:
        raise HTTPException(status_code=400, detail="Empty batch")
    if len(data_list) > limit:
        raise HTTPException(status_code=400, detail=f"Batch size {len(data_list)} exceeds MAX_BATCH_SIZE={limit}")

    BATCH_SIZE.observe(len(data_list))
    adapter = _adapter_or_503("batch")

    errors: Dict[int, str] = {}
    valid: Dict[int, ChurnInput] = {}
    for idx, raw in enumerate(data_list):
        if not isinstance(raw, dict):
            errors[idx] = "record must be a JSON object"
            continue
        try:
            valid[idx] = ChurnInput.model_validate(raw)
        except ValidationError as exc:
            errors[idx] = _format_validation_error(exc)

    scored = pd.DataFrame()
    if valid:
        features = pd.DataFrame([v.to_canonical() for v in valid.values()], index=list(valid.keys()), columns=CANONICAL_FEATURES)
        try:
            scored, scoring_errors = _score_isolating_errors(adapter, features)
        except Exception as e:
            PREDICTION_ERRORS.labels(endpoint="batch", reason="scoring").inc(len(valid))
            logger.error(f"Batch scoring failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Batch prediction failed: {e}")
        errors.update(scoring_errors)
        if len(scored):
            ok_idx = list(scored.index)
            _schedule_log(background_tasks, adapter, features.loc[ok_idx], scored, "batch", [valid[i].customer_id for i in ok_idx])

    results: List[BatchRecordResult] = []
    for idx in range(len(data_list)):
        if idx in errors:
            results.append(BatchRecordResult(index=idx, status="error", error=errors[idx]))
        else:
            r = scored.loc[idx]
            results.append(
                BatchRecordResult(
                    index=idx,
                    status="ok",
                    probability_churn=float(r["probability_churn"]),
                    predicted_class=int(r["predicted_class"]),
                    confidence=float(r["confidence"]),
                    threshold=float(r["threshold"]),
                )
            )

    n_ok = sum(1 for r in results if r.status == "ok")
    n_churn = sum(1 for r in results if r.status == "ok" and r.predicted_class == 1)
    PREDICTIONS.labels(endpoint="batch", result="churn").inc(n_churn)
    PREDICTIONS.labels(endpoint="batch", result="no_churn").inc(n_ok - n_churn)
    if errors:
        PREDICTION_ERRORS.labels(endpoint="batch", reason="validation").inc(len(errors))
    logger.info(f"Batch prediction completed: {n_ok} ok, {len(errors)} errors")

    return BatchPredictionResponse(
        model_source=adapter.source,
        model_version=adapter.version,
        summary=BatchSummary(total=len(data_list), succeeded=n_ok, failed=len(errors), max_batch_size=limit),
        results=results,
    )
