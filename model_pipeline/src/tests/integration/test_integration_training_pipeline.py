"""
Integration tests for GenericBinaryClassifierTrainer (offline: MLflow mocked).

Covers: 3-way stratified split without overlap, train-only preprocessing,
early stopping on the VALIDATION split (never test), validation/test metric
logging and the probability semantics of the logged pyfunc wrapper.
"""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.model.xgboost_trainer import (
    PROBABILITY_SEMANTICS,
    BinaryClassifierWrapper,
    GenericBinaryClassifierTrainer,
)
from src.tests.integration.synthetic import FEATURES, TARGET


@pytest.fixture
def trainer(mock_tracker):
    def _make(model_type="xgboost", config=None):
        return GenericBinaryClassifierTrainer(config=config or {}, experiment_tracker=mock_tracker, model_type=model_type)

    return _make


def _split(tr, data):
    return tr.prepare_data(data=data, target_col=TARGET, feature_cols=FEATURES, test_size=0.2, val_size=0.2, random_state=42)


def test_prepare_data_three_way_split_is_disjoint_and_stratified(trainer, churn_data):
    tr = trainer()
    X_train, X_val, X_test, y_train, y_val, y_test = _split(tr, churn_data)
    n = len(churn_data)
    assert len(X_train) + len(X_val) + len(X_test) == n
    assert len(X_test) == pytest.approx(0.20 * n, abs=2)
    assert len(X_val) == pytest.approx(0.16 * n, abs=2)
    assert len(X_train) == pytest.approx(0.64 * n, abs=2)
    idx = [set(X_train.index), set(X_val.index), set(X_test.index)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert idx[0] | idx[1] | idx[2] == set(churn_data.index)
    rate = churn_data[TARGET].mean()
    for y in (y_train, y_val, y_test):
        assert y.mean() == pytest.approx(rate, abs=0.02)
    assert tr.feature_names == FEATURES


@pytest.mark.parametrize("model_type,cls", [("xgboost", XGBClassifier), ("lightgbm", LGBMClassifier)])
@patch("src.model.xgboost_trainer.mlflow")
def test_early_stopping_uses_validation_split_not_test(mock_mlflow, trainer, churn_data, model_type, cls):
    tr = trainer(model_type)
    X_train, X_val, X_test, y_train, y_val, y_test = _split(tr, churn_data)
    captured = {}
    original_fit = cls.fit

    def spy_fit(self, X, y, *args, **kwargs):
        captured["X"], captured["eval_set"] = X, kwargs.get("eval_set")
        return original_fit(self, X, y, *args, **kwargs)

    params = {"n_estimators": 400, "learning_rate": 0.2, "random_state": 42, "early_stopping_rounds": 10}
    if model_type == "lightgbm":
        params["verbose"] = -1
    with patch.object(cls, "fit", autospec=True, side_effect=spy_fit):
        tr.train(X_train, y_train, X_val, y_val, params=params, X_test=X_test, y_test=y_test)

    (X_eval, y_eval), = captured["eval_set"]
    assert len(captured["X"]) == len(X_train)
    assert len(X_eval) == len(X_val) != len(X_test)
    np.testing.assert_array_equal(np.asarray(y_eval), y_val.to_numpy())
    # eval rows are the transformed validation rows, not test rows
    np.testing.assert_allclose(X_eval.to_numpy(float), tr.preprocessor.transform(X_val).to_numpy(float))
    # early stopping actually stopped before the iteration cap
    assert tr.fit_info["best_iteration"] < 399


@patch("src.model.xgboost_trainer.mlflow")
def test_preprocessing_is_fit_on_training_split_only(mock_mlflow, trainer, churn_data):
    data = churn_data.copy()
    tr = trainer("logistic_regression")
    X_train, X_val, X_test, y_train, y_val, y_test = _split(tr, data)
    # a category that exists only outside the training split
    X_test = X_test.copy()
    X_test.loc[X_test.index[:5], "subscription_type"] = "Platinum"
    tr.train(X_train, y_train, X_val, y_val, params={"max_iter": 2000}, X_test=X_test, y_test=y_test)

    learnt = dict(zip(["gender", "subscription_type", "contract_length"], tr.preprocessor.named_transformers_["categorical"].categories_))
    assert "Platinum" not in learnt["subscription_type"]
    assert set(learnt["subscription_type"]) == set(X_train["subscription_type"])
    # unseen category is scored (all-zero one-hot), not a crash
    p = tr.model.predict_proba(X_test.iloc[:5])[:, 1]
    assert np.isfinite(p).all()


@patch("src.model.xgboost_trainer.mlflow")
def test_validation_and_test_metrics_are_logged_separately(mock_mlflow, trainer, churn_data, mock_tracker):
    tr = trainer("xgboost")
    X_train, X_val, X_test, y_train, y_val, y_test = _split(tr, churn_data)
    tr.train(X_train, y_train, X_val, y_val, params={"n_estimators": 200, "learning_rate": 0.2, "early_stopping_rounds": 10}, X_test=X_test, y_test=y_test)
    m = mock_tracker.metrics
    for key in ("val_roc_auc", "val_f1_score", "val_accuracy", "test_roc_auc", "test_accuracy", "training_f1_score", "best_iteration"):
        assert key in m, key
    assert m["val_roc_auc"] > 0.6  # real signal in the synthetic data
    assert mock_mlflow.log_figure.call_count == 2  # test-split plots only


@patch("src.model.xgboost_trainer.mlflow")
def test_wrapper_returns_positive_class_probability(mock_mlflow, trainer, churn_data):
    tr = trainer("xgboost")
    X_train, X_val, X_test, y_train, y_val, y_test = _split(tr, churn_data)
    tr.train(X_train, y_train, X_val, y_val, params={"n_estimators": 200, "learning_rate": 0.2, "early_stopping_rounds": 10})
    wrapper = tr.build_wrapper()
    assert wrapper.probability_semantics == PROBABILITY_SEMANTICS

    raw_test = churn_data.loc[X_test.index, FEATURES]
    p = wrapper.predict(None, raw_test, params={"return_probs": True})
    expected = tr.model.predict_proba(raw_test)[:, 1]
    np.testing.assert_allclose(p, expected)
    # P(churn) must take values below 0.5 too (max(p, 1-p) never does)
    assert (p < 0.5).any() and (p > 0.5).any()

    both = wrapper.predict(None, raw_test, params={"return_both": True})
    assert list(both.columns) == ["probability_churn", "predicted_class", "confidence", "threshold", "prediction"]
    np.testing.assert_allclose(both["probability_churn"], p)
    np.testing.assert_array_equal(both["predicted_class"], (p >= 0.5).astype(int))
    np.testing.assert_allclose(both["confidence"], np.maximum(p, 1 - p))
    labels = wrapper.predict(None, raw_test)
    np.testing.assert_array_equal(labels, (p >= 0.5).astype(int))


def test_wrapper_decodes_labels_and_handles_class_order():
    from sklearn.preprocessing import LabelEncoder

    class Fixed:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            p = np.array([0.1, 0.8])
            return np.column_stack([1 - p, p])

    le = LabelEncoder().fit(["No", "Yes"])
    w = BinaryClassifierWrapper(Fixed(), "x", ["a"], label_encoder=le)
    df = pd.DataFrame({"a": [1, 2]})
    np.testing.assert_allclose(w.predict(None, df, params={"return_probs": True}), [0.1, 0.8])
    assert list(w.predict(None, df)) == ["No", "Yes"]


@patch("src.model.xgboost_trainer.mlflow")
def test_save_model_logs_under_configured_name_with_params_signature(mock_mlflow, trainer, churn_data):
    tr = trainer("decision_tree")
    X_train, X_val, X_test, y_train, y_val, y_test = _split(tr, churn_data)
    tr.train(X_train, y_train, X_val, y_val, params={"max_depth": 3})
    tr.save_model(model_name="decision_tree_churn", input_example=churn_data[FEATURES].head(5))
    kwargs = mock_mlflow.pyfunc.log_model.call_args.kwargs
    assert kwargs["artifact_path"] == "decision_tree_churn"
    assert isinstance(kwargs["python_model"], BinaryClassifierWrapper)
    params_schema = kwargs["signature"].params
    assert params_schema is not None and {p.name for p in params_schema.params} == {"return_probs", "return_both"}


def test_real_mlflow_pyfunc_roundtrip_returns_p_churn_for_float_inputs(trainer, churn_data, tmp_path):
    """Offline round trip through a local file-based MLflow store.

    Guards two regressions: params must be declared in the signature (else
    MLflow drops ``return_probs``) and numeric inputs must be typed double
    (the serving API sends floats; an int64 schema rejects them).
    """
    import mlflow

    mlflow.set_tracking_uri((tmp_path / "store").as_uri())
    tr = trainer("xgboost")
    X_train, X_val, X_test, y_train, y_val, y_test = _split(tr, churn_data)
    exp = mlflow.create_experiment("offline-roundtrip", artifact_location=(tmp_path / "artifacts").as_uri())
    with mlflow.start_run(experiment_id=exp) as run:
        tr.train(X_train, y_train, X_val, y_val, params={"n_estimators": 60, "learning_rate": 0.2, "early_stopping_rounds": 10})
        tr.save_model("xgboost_churn", churn_data[FEATURES].head(5))

    loaded = mlflow.pyfunc.load_model(f"runs:/{run.info.run_id}/xgboost_churn")
    raw = churn_data.loc[X_test.index[:25], FEATURES].copy()
    num = raw.select_dtypes(include="number").columns
    raw[num] = raw[num].astype(float)
    p = np.asarray(loaded.predict(raw, params={"return_probs": True}), dtype=float)
    np.testing.assert_allclose(p, tr.model.predict_proba(raw)[:, 1], rtol=1e-6)
    assert loaded.unwrap_python_model().probability_semantics == PROBABILITY_SEMANTICS
