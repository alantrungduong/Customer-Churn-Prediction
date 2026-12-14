"""Request / response schemas.

Numeric bounds and category domains come from ``churn_v2.config`` (the same
schema used for training and drift monitoring). They cover the ranges the
data simulator generates (e.g. Total_Spend up to 1200). Out-of-range values
are rejected with HTTP 422; nothing is clipped.
"""
import os
import sys
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

_SERVICE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SERVICE_ROOT not in sys.path:
    sys.path.insert(0, _SERVICE_ROOT)

from pre_processing import (  # noqa: E402
    CATEGORY_DOMAINS,
    NUMERIC_DOMAINS,
    SCHEMA_TO_CANONICAL,
    normalise_category,
)


def _rng(feature: str) -> dict:
    lo, hi = NUMERIC_DOMAINS[feature]
    return {"ge": lo, "le": hi}


class ChurnInput(BaseModel):
    """Input schema for churn prediction (public field names)."""

    Age: int = Field(..., description="Customer age (years)", **_rng("age"))
    Gender: str = Field(..., description="Customer gender", json_schema_extra={"enum": CATEGORY_DOMAINS["gender"]})
    Tenure: int = Field(..., description="Months with company", **_rng("tenure_months"))
    Usage_Frequency: int = Field(..., description="Monthly usage frequency", **_rng("usage_frequency"))
    Support_Calls: int = Field(..., description="Number of support calls", **_rng("support_calls"))
    Payment_Delay: int = Field(..., description="Payment delay in days", **_rng("payment_delay_days"))
    Subscription_Type: str = Field(
        ..., description="Subscription tier", json_schema_extra={"enum": CATEGORY_DOMAINS["subscription_type"]}
    )
    Contract_Length: str = Field(
        ..., description="Contract duration", json_schema_extra={"enum": CATEGORY_DOMAINS["contract_length"]}
    )
    Total_Spend: float = Field(..., description="Total amount spent", **_rng("total_spend"))
    Last_Interaction: int = Field(..., description="Days since last interaction", **_rng("last_interaction_days"))
    customer_id: Optional[str] = Field(None, description="Optional identifier, echoed and logged for monitoring")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Age": 30,
                "Gender": "Female",
                "Tenure": 39,
                "Usage_Frequency": 14,
                "Support_Calls": 5,
                "Payment_Delay": 18,
                "Subscription_Type": "Standard",
                "Contract_Length": "Annual",
                "Total_Spend": 932.0,
                "Last_Interaction": 17,
            }
        }
    )

    # Casing is normalised in exactly one place (pre_processing.normalise_category);
    # an unknown value raises ValueError, which FastAPI turns into a 422.
    @field_validator("Gender", mode="before")
    @classmethod
    def _gender(cls, v):
        return normalise_category("gender", v)

    @field_validator("Subscription_Type", mode="before")
    @classmethod
    def _subscription(cls, v):
        return normalise_category("subscription_type", v)

    @field_validator("Contract_Length", mode="before")
    @classmethod
    def _contract(cls, v):
        return normalise_category("contract_length", v)

    def to_canonical(self) -> Dict[str, Any]:
        """Return the features under canonical (churn_v2) names."""
        data = self.model_dump()
        return {canonical: data[public] for public, canonical in SCHEMA_TO_CANONICAL.items()}


class ChurnPrediction(BaseModel):
    """Single prediction response (same fields for /predict/ and /predict/by-customer-id)."""

    model_config = ConfigDict(protected_namespaces=())

    probability_churn: float = Field(..., description="Calibrated P(churn = 1) for this customer")
    predicted_class: int = Field(..., description="1 = churn, 0 = active (probability_churn >= threshold)")
    confidence: float = Field(..., description="Probability of the predicted class (NOT P(churn))")
    threshold: float = Field(..., description="Decision threshold applied to probability_churn")
    model_source: str = Field(..., description="churn_v2_bundle | mlflow_pyfunc")
    model_version: str = Field(..., description="Identifier of the loaded model artifact")
    customer_id: Optional[str] = None


class CustomerIdInput(BaseModel):
    """Input schema for Feast-backed churn prediction"""

    customer_id: str = Field(..., description="Customer identifier used to fetch online features from Feast")


class BatchRecordResult(BaseModel):
    index: int = Field(..., description="Position of the record in the request list")
    status: Literal["ok", "error"]
    probability_churn: Optional[float] = None
    predicted_class: Optional[int] = None
    confidence: Optional[float] = None
    threshold: Optional[float] = None
    error: Optional[str] = Field(None, description="Validation/scoring error; no prediction is substituted")


class BatchSummary(BaseModel):
    total: int
    succeeded: int
    failed: int
    max_batch_size: int = Field(..., description="Configured request-size limit (MAX_BATCH_SIZE), not a throughput figure")


class BatchPredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_source: str
    model_version: str
    summary: BatchSummary
    results: List[BatchRecordResult]


class HealthResponse(BaseModel):
    """Liveness response (does not trigger model loading)."""

    status: str
    model_loaded: bool
    timestamp: str


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    ready: bool
    model_source: Optional[str] = None
    model_version: Optional[str] = None
    reason: Optional[str] = None


class DriftMetricsResponse(BaseModel):
    """Drift report computed with churn_v2.monitoring.drift.drift_report.

    Alerting is based on PSI/CSI (effect size); KS / chi-square p-values are
    reported Bonferroni-adjusted alongside.
    """

    status: str = Field(..., description="ok | warning | alert")
    recommendation: str
    n_reference: int
    n_current: int
    n_features_major: int
    n_features_moderate: int
    alpha: float = Field(..., description="Significance level applied to Bonferroni-adjusted p-values")
    features: List[Dict[str, Any]] = Field(..., description="Per-feature test statistic, p-values, CSI and missingness")
    score_psi: Optional[float] = Field(None, description="PSI of probability_churn (if both datasets contain it)")
    score_psi_status: Optional[str] = None
    score_ks: Optional[Dict[str, Any]] = None
    current_window_days: int
    reference_file: str
    current_file: str
    timestamp: str
