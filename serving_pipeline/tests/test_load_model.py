"""Unit tests for the model adapter and service configuration."""
import sys
import types

import numpy as np
import pandas as pd
import pytest


class _FakeWrapper:
    def __init__(self, semantics):
        if semantics is not None:
            self.probability_semantics = semantics


class _FakePyfunc:
    def __init__(self, probs, semantics="positive_class"):
        self.probs = np.asarray(probs, float)
        self.semantics = semantics
        self.calls = []
        self.metadata = types.SimpleNamespace(run_id="run123")

    def unwrap_python_model(self):
        return _FakeWrapper(self.semantics)

    def predict(self, X, params=None):
        self.calls.append(params)
        return self.probs[: len(X)]


def _frame(n=3):
    return pd.DataFrame(
        {
            "age": [30] * n, "tenure_months": [10] * n, "usage_frequency": [5] * n, "support_calls": [1] * n,
            "payment_delay_days": [3] * n, "total_spend": [500.0] * n, "last_interaction_days": [4] * n,
            "gender": ["Male"] * n, "subscription_type": ["Basic"] * n, "contract_length": ["Monthly"] * n,
        }
    )


def _patch_mlflow(monkeypatch, fake):
    mlflow = types.ModuleType("mlflow")
    mlflow.set_tracking_uri = lambda uri: None
    mlflow.pyfunc = types.SimpleNamespace(load_model=lambda uri: fake)
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)


def test_mlflow_adapter_probability_semantics(monkeypatch):
    from load_model import MlflowModelAdapter

    fake = _FakePyfunc([0.2, 0.7, 0.5])
    _patch_mlflow(monkeypatch, fake)
    adapter = MlflowModelAdapter.from_uri("models:/m@champion")
    out = adapter.predict_frame(_frame())
    assert fake.calls == [{"return_probs": True}]
    assert list(out.columns) == ["probability_churn_raw", "probability_churn", "predicted_class", "confidence", "threshold"]
    np.testing.assert_allclose(out["probability_churn"], [0.2, 0.7, 0.5])
    np.testing.assert_allclose(out["probability_churn_raw"], out["probability_churn"])
    assert out["predicted_class"].tolist() == [0, 1, 1]
    np.testing.assert_allclose(out["confidence"], [0.8, 0.7, 0.5])
    assert (out["threshold"] == 0.5).all()
    assert adapter.source == "mlflow_pyfunc" and "run123" in adapter.version


def test_mlflow_adapter_rejects_legacy_max_probability_models(monkeypatch):
    from load_model import MlflowModelAdapter

    _patch_mlflow(monkeypatch, _FakePyfunc([0.9], semantics=None))
    with pytest.raises(RuntimeError, match="max\\(p, 1-p\\)"):
        MlflowModelAdapter.from_uri("models:/m@champion")


def test_bundle_path_takes_precedence_over_model_uri(monkeypatch, bundle_file):
    import load_model

    monkeypatch.setenv("CHURN_V2_BUNDLE_PATH", str(bundle_file))
    monkeypatch.setenv("MODEL_URI", "models:/should-not-be-used@champion")
    adapter = load_model.load_model_adapter()
    assert adapter.source == "churn_v2_bundle"


def test_missing_bundle_file_is_not_ready(monkeypatch, tmp_path):
    import load_model

    monkeypatch.setenv("CHURN_V2_BUNDLE_PATH", str(tmp_path / "missing.joblib"))
    load_model.reset_model_cache()
    with pytest.raises(load_model.ModelNotReadyError, match="does not exist"):
        load_model.get_model_adapter()
    assert load_model.model_status()["loaded"] is False
    load_model.reset_model_cache()


def test_max_batch_size_config(monkeypatch):
    import service_config

    monkeypatch.delenv("MAX_BATCH_SIZE", raising=False)
    assert service_config.max_batch_size() == 1000
    monkeypatch.setenv("MAX_BATCH_SIZE", "25")
    assert service_config.max_batch_size() == 25
    for bad in ("0", "-3", "abc"):
        monkeypatch.setenv("MAX_BATCH_SIZE", bad)
        with pytest.raises(ValueError):
            service_config.max_batch_size()


def test_relative_paths_resolve_inside_service_root(monkeypatch):
    import service_config

    monkeypatch.delenv("PRODUCTION_LOG_PATH", raising=False)
    monkeypatch.delenv("REFERENCE_DATA_PATH", raising=False)
    assert service_config.production_log_path() == (service_config.SERVICE_ROOT / "api" / "data" / "production.csv").resolve()
    assert service_config.reference_data_path().parent == service_config.production_log_path().parent
