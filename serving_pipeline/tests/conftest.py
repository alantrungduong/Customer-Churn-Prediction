"""Fixtures for serving API tests.

A tiny real churn_v2 ModelBundle is trained once per session on simulated
data, so the API is tested end-to-end against the same artifact type that is
served in production (no MLflow server, no Feast/Redis required).
"""
import sys
import warnings
from pathlib import Path

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
for p in (SERVICE_ROOT, SERVICE_ROOT / "api"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

warnings.filterwarnings("ignore")

from churn_v2 import config as churn_config  # noqa: E402
from churn_v2.data.sources import generate_simulated  # noqa: E402
from churn_v2.evaluation.calibration import ProbabilityCalibrator  # noqa: E402
from churn_v2.models.registry import ExperimentSpec  # noqa: E402
from churn_v2.models.training import fit_final  # noqa: E402
from churn_v2.serving.bundle import ModelBundle  # noqa: E402

# canonical name -> public request field name
CANONICAL_TO_PUBLIC = {
    "age": "Age",
    "tenure_months": "Tenure",
    "usage_frequency": "Usage_Frequency",
    "support_calls": "Support_Calls",
    "payment_delay_days": "Payment_Delay",
    "total_spend": "Total_Spend",
    "last_interaction_days": "Last_Interaction",
    "gender": "Gender",
    "subscription_type": "Subscription_Type",
    "contract_length": "Contract_Length",
}
INT_FIELDS = {"Age", "Tenure", "Usage_Frequency", "Support_Calls", "Payment_Delay", "Last_Interaction"}


def row_to_payload(row) -> dict:
    out = {}
    for canonical, public in CANONICAL_TO_PUBLIC.items():
        v = row[canonical]
        out[public] = int(v) if public in INT_FIELDS else (float(v) if public == "Total_Spend" else str(v))
    return out


@pytest.fixture(scope="session")
def sim_data():
    return generate_simulated(2000, seed=1)


@pytest.fixture(scope="session")
def bundle(sim_data):
    X = sim_data[churn_config.RAW_FEATURES]
    y = sim_data[churn_config.TARGET]
    pipe, _ = fit_final(ExperimentSpec("logistic_regression"), X, y)
    return ModelBundle(pipe, ProbabilityCalibrator("none"), 0.5)


@pytest.fixture(scope="session")
def bundle_file(bundle, tmp_path_factory):
    path = tmp_path_factory.mktemp("bundle") / "model_bundle.joblib"
    bundle.save(path)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch, bundle_file):
    """Point the service at the test bundle and per-test data files."""
    monkeypatch.setenv("CHURN_V2_BUNDLE_PATH", str(bundle_file))
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.delenv("MAX_BATCH_SIZE", raising=False)
    monkeypatch.setenv("PRODUCTION_LOG_PATH", str(tmp_path / "data" / "production.csv"))
    monkeypatch.setenv("REFERENCE_DATA_PATH", str(tmp_path / "data" / "reference_data.csv"))
    return tmp_path


@pytest.fixture
def client(env):
    import load_model
    import main
    from fastapi.testclient import TestClient

    load_model.reset_model_cache()
    with TestClient(main.app) as c:
        yield c
    load_model.reset_model_cache()


@pytest.fixture
def payload():
    return {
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
