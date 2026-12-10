"""
Drift monitoring endpoint.

Data locations are configuration only (env ``REFERENCE_DATA_PATH`` and
``PRODUCTION_LOG_PATH``, see ``service_config.py``). Clients can no longer
pass file paths: the former ``reference_path`` / ``current_path`` query
parameters allowed reading arbitrary files (path traversal) and are rejected
with HTTP 400 if supplied.
"""
import logging
import os
import sys
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import service_config  # noqa: E402
from monitoring import compute_drift, load_current_data, load_reference_data, render_evidently_html  # noqa: E402
from schemas import DriftMetricsResponse  # noqa: E402

router = APIRouter(prefix="/monitor", tags=["Monitoring"])
logger = logging.getLogger(__name__)

_REMOVED_PATH_PARAMS = ("reference_path", "current_path")


@router.get("/drift", response_model=DriftMetricsResponse)
def check_drift(
    request: Request,
    format: str = Query("json", pattern="^(json|html)$", description="json (churn_v2 drift report) or html (Evidently, optional)"),
    days: int = Query(30, ge=1, le=365, description="Number of recent days of production log to compare"),
    alpha: float = Query(0.01, gt=0, lt=1, description="Significance level for Bonferroni-adjusted p-values"),
):
    """Compare the configured reference data with recent production predictions.

    Alerting uses PSI/CSI (effect size); KS / chi-square p-values are reported
    with a Bonferroni correction. Concept drift cannot be assessed here: the
    production log has no ground-truth labels.
    """
    supplied = [p for p in _REMOVED_PATH_PARAMS if p in request.query_params]
    if supplied:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Query parameter(s) {supplied} are not accepted. Data locations are server configuration "
                "(REFERENCE_DATA_PATH, PRODUCTION_LOG_PATH)."
            ),
        )

    ref_path = service_config.reference_data_path()
    cur_path = service_config.production_log_path()
    try:
        reference_df = load_reference_data(ref_path)
        current_df = load_current_data(cur_path, days=days)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if format == "html":
        try:
            html = render_evidently_html(reference_df, current_df)
        except ImportError as e:
            raise HTTPException(status_code=501, detail=f"Evidently is not installed; HTML report unavailable ({e})")
        return HTMLResponse(content=html)

    try:
        metrics = compute_drift(reference_df, current_df, alpha=alpha)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error computing drift: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Drift computation failed: {e}")

    return DriftMetricsResponse(
        status=metrics["status"],
        recommendation=metrics["recommendation"],
        n_reference=metrics["n_reference"],
        n_current=metrics["n_current"],
        n_features_major=metrics["n_features_major"],
        n_features_moderate=metrics["n_features_moderate"],
        alpha=metrics["alpha"],
        features=metrics["features"],
        score_psi=metrics.get("score_psi"),
        score_psi_status=metrics.get("score_psi_status"),
        score_ks=metrics.get("score_ks"),
        current_window_days=days,
        # Only file names are returned; absolute server paths are not exposed.
        reference_file=ref_path.name,
        current_file=cur_path.name,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
