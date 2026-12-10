"""
Health endpoints.

* ``GET /health/``      liveness: the process is up. Never loads the model.
* ``GET /health/live``  liveness alias for orchestrators.
* ``GET /health/ready`` readiness: 200 only when a model is loaded (attempts
  a load if none is cached), otherwise 503 with the reason.
"""
import os
import sys
from datetime import datetime, timezone

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from load_model import ModelNotReadyError, get_model_adapter, model_status  # noqa: E402
from schemas import HealthResponse, ReadinessResponse  # noqa: E402

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/", response_model=HealthResponse)
async def health_check():
    """Liveness: reports whether a model is currently loaded without loading it."""
    return HealthResponse(
        status="healthy",
        model_loaded=bool(model_status()["loaded"]),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@router.get("/ready", response_model=ReadinessResponse, responses={503: {"model": ReadinessResponse}})
def readiness_check():
    """Readiness: 200 when a model is loaded and can serve, else 503."""
    try:
        adapter = get_model_adapter()
    except ModelNotReadyError as exc:
        return JSONResponse(status_code=503, content=ReadinessResponse(ready=False, reason=str(exc)).model_dump())
    return ReadinessResponse(ready=True, model_source=adapter.source, model_version=adapter.version)


@router.get("/live")
async def liveness_check():
    """Kubernetes liveness probe"""
    return {"alive": True}


@router.get("/sample-customers")
async def sample_customers(n: int = Query(10, ge=1, le=100)):
    """
    Return n sample customer_ids from the feature store parquet.
    Use these IDs with POST /predict/by-customer-id.
    """
    import pandas as pd

    feast_repo = os.getenv(
        "FEAST_REPO_PATH",
        "/app/churn_feature_store/churn_features/feature_repo",
    )
    parquet_path = os.path.join(feast_repo, "data", "processed_churn_data.parquet")

    if not os.path.exists(parquet_path):
        return {"error": "Feature parquet not found. Run lakehouse_etl DAG first.", "customer_ids": []}

    try:
        df = pd.read_parquet(parquet_path, columns=["customer_id"])
        ids = df["customer_id"].dropna().astype(str).unique().tolist()
        return {
            "total_in_parquet": len(ids),
            "sample_customer_ids": ids[:n],
        }
    except Exception as e:
        return {"error": str(e), "customer_ids": []}
