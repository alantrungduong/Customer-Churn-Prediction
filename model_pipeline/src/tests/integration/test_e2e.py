"""
End-to-end tests of the training / evaluation scripts, fully offline.

``ExperimentTracker`` and the ``mlflow`` module used by the trainer are
mocked, so no MLflow server or MinIO is needed. Real data flows through
train.py's main(): CSV -> 3-way split -> train-only preprocessing -> model
with early stopping on validation -> logged pyfunc wrapper.
"""
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

from src.tests.integration.synthetic import FEATURES, TARGET, make_churn_data


def _write_config(tmp_path, model_type="xgboost", name="xgboost_churn", params=None, thresholds=None):
    cfg = {
        "mlflow": {"tracking_uri": "http://unused:5000", "experiment_name": "offline", "tags": {"task": "churn_prediction"}},
        "model": {
            "model_type": model_type,
            "name": name,
            "type": "classifier",
            "train_test_split": 0.2,
            "validation_split": 0.2,
            "random_state": 42,
            "parameters": params or {"n_estimators": 300, "learning_rate": 0.2, "max_depth": 3, "early_stopping_rounds": 10, "n_jobs": 1},
        },
        "evaluation": {"thresholds": thresholds or {"accuracy_score": 0.5}},
        "features": {"target_column": TARGET, "training_features": FEATURES},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_train_script_end_to_end_offline(tmp_path, mock_tracker, monkeypatch):
    from src.scripts import train as train_script

    data_path = tmp_path / "train.csv"
    make_churn_data(1200, seed=3).to_csv(data_path, index=False)
    cfg = _write_config(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    with patch.object(train_script, "ExperimentTracker", return_value=mock_tracker), patch(
        "src.model.xgboost_trainer.mlflow"
    ) as mock_mlflow, patch.object(sys, "argv", ["train.py", "--config", str(cfg), "--training-data-path", str(data_path)]):
        train_script.main()

    logged = mock_mlflow.pyfunc.log_model.call_args.kwargs
    assert logged["artifact_path"] == "xgboost_churn"  # register_model.py resolves runs:/<id>/<config name>
    wrapper = logged["python_model"]

    # split sizes logged (64/16/20 of 1200)
    n_logged = [c.args[0] for c in mock_tracker.log_params.call_args_list if "n_train" in c.args[0]][0]
    assert n_logged == {"n_train": 768, "n_val": 192, "n_test": 240}
    assert {"val_roc_auc", "test_roc_auc", "best_iteration"} <= set(mock_tracker.metrics)
    assert mock_tracker.metrics["best_iteration"] < 299

    # serving-style call on RAW features (strings, mixed case not required)
    raw = make_churn_data(50, seed=99)[FEATURES]
    p = np.asarray(wrapper.predict(None, raw, params={"return_probs": True}))
    assert p.shape == (50,) and ((p >= 0) & (p <= 1)).all() and (p < 0.5).any()


def _run_eval(tmp_path, monkeypatch, metrics, thresholds):
    from src.scripts import eval as eval_script

    data_path = tmp_path / "holdout.csv"
    make_churn_data(100, seed=5).to_csv(data_path, index=False)
    cfg = _write_config(tmp_path, thresholds=thresholds)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    tracker = MagicMock()
    tracker.start_run.return_value.__enter__.return_value.info.run_id = "eval-run"

    with patch.object(eval_script, "ExperimentTracker", return_value=tracker), patch.object(
        eval_script.ModelEvaluator, "evaluate_model", return_value=metrics
    ), patch.object(eval_script.ModelEvaluator, "get_metrics_summary", return_value=MagicMock(to_string=lambda: "")), patch.object(
        sys, "argv", ["eval.py", "--config", str(cfg), "--run-id", "abc", "--eval-data-path", str(data_path), "--validate-thresholds"]
    ):
        return eval_script.main(), tracker


def test_eval_returns_nonzero_when_thresholds_fail(tmp_path, monkeypatch):
    code, tracker = _run_eval(tmp_path, monkeypatch, {"accuracy_score": 0.40, "f1_score": 0.3}, {"accuracy_score": 0.8})
    assert code == 1
    tracker.set_tag.assert_any_call("validation_passed", "False")


def test_eval_returns_zero_when_thresholds_pass(tmp_path, monkeypatch):
    code, _ = _run_eval(tmp_path, monkeypatch, {"accuracy_score": 0.90}, {"accuracy_score": 0.8})
    assert code == 0

