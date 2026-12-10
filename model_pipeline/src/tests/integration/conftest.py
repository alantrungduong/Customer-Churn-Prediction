"""Fixtures for offline integration tests (no MLflow server, no MinIO).

The dataset mimics the canonical churn schema (numeric + categorical
features) with a real signal, so early stopping and ROC-AUC are meaningful.
"""
from contextlib import contextmanager
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.tests.integration.synthetic import FEATURES, TARGET, make_churn_data  # noqa: E402,F401


@pytest.fixture
def churn_data():
    return make_churn_data()


@pytest.fixture
def mock_tracker():
    """ExperimentTracker stand-in that records logged metrics in memory."""
    tracker = MagicMock()
    tracker.metrics = {}

    def log_metric(key, value, step=None):
        tracker.metrics[key] = value

    def log_metrics(metrics, step=None):
        tracker.metrics.update(metrics)

    tracker.log_metric.side_effect = log_metric
    tracker.log_metrics.side_effect = log_metrics

    @contextmanager
    def start_run(run_name=None, tags=None, nested=True):
        run = MagicMock()
        run.info.run_id = "offline-run-id"
        yield run

    tracker.start_run.side_effect = start_run
    return tracker


@pytest.fixture
def model_config():
    return {
        "model_type": "xgboost",
        "name": "xgboost_churn",
        "type": "classifier",
        "train_test_split": 0.2,
        "validation_split": 0.2,
        "random_state": 42,
        "parameters": {
            "n_estimators": 400,
            "max_depth": 3,
            "learning_rate": 0.2,
            "eval_metric": "logloss",
            "early_stopping_rounds": 10,
            "random_state": 42,
            "n_jobs": 1,
        },
    }
