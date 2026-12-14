"""Tests for infra/docker/airflow/dags/churn_retraining_dag.py.

Airflow is not installed in the test environment, so minimal stand-ins for
``airflow.DAG`` and the operators are injected. mlflow is replaced by a fake
module inside each test. The DAG module must import without mlflow.
"""
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

DAG_PATH = Path(__file__).resolve().parents[4] / "infra" / "docker" / "airflow" / "dags" / "churn_retraining_dag.py"


class _Op:
    def __init__(self, task_id, **kwargs):
        self.task_id = task_id
        self.kwargs = kwargs
        self.downstream = set()

    def __rshift__(self, other):
        self.downstream.add(other.task_id)
        return other


class _DAG:
    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def dag_module(monkeypatch):
    airflow = types.ModuleType("airflow")
    airflow.DAG = _DAG
    bash = types.ModuleType("airflow.providers.standard.operators.bash")
    bash.BashOperator = _Op
    python = types.ModuleType("airflow.providers.standard.operators.python")
    python.PythonOperator = _Op
    for name, mod in {
        "airflow": airflow,
        "airflow.providers": types.ModuleType("airflow.providers"),
        "airflow.providers.standard": types.ModuleType("airflow.providers.standard"),
        "airflow.providers.standard.operators": types.ModuleType("airflow.providers.standard.operators"),
        "airflow.providers.standard.operators.bash": bash,
        "airflow.providers.standard.operators.python": python,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    # Parse-time import must not need mlflow: make any import of it fail.
    monkeypatch.setitem(sys.modules, "mlflow", None)
    spec = importlib.util.spec_from_file_location("churn_retraining_dag_under_test", DAG_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TI:
    def __init__(self, pulls=None):
        self.pushed = {}
        self.pulls = pulls or {}

    def xcom_push(self, key, value):
        self.pushed[key] = value

    def xcom_pull(self, task_ids, key):
        return self.pulls[key]


def _fake_mlflow(monkeypatch, runs_by_experiment=None, client=None):
    fake = types.ModuleType("mlflow")
    fake.set_tracking_uri = lambda uri: None
    fake.search_runs = lambda experiment_names, **kw: runs_by_experiment.get(experiment_names[0], pd.DataFrame())
    fake.register_model = MagicMock(return_value=SimpleNamespace(version="7"))
    fake.MlflowClient = MagicMock(return_value=client or MagicMock())
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    return fake


def test_dag_structure_and_no_champion_task(dag_module):
    src = DAG_PATH.read_text(encoding="utf-8")
    assert "register_champion" not in src
    assert dag_module.SELECTION_METRIC == "val_roc_auc"
    assert dag_module.find_best.downstream == {"evaluate_best_model"}
    # registration runs only downstream of the evaluation gate
    assert dag_module.evaluate_best.downstream == {"register_challenger"}
    assert "trigger_rule" not in dag_module.register_best.kwargs  # default all_success
    assert all(t.downstream == {"find_best_model"} for t in dag_module.train_tasks.values())
    assert dag_module.split.downstream == {f"train_{m}" for m in dag_module.MODELS}


def test_find_best_model_ranks_by_validation_metric(dag_module, monkeypatch):
    exp = {m: meta["experiment"] for m, meta in dag_module.MODELS.items()}
    runs = {
        # xgboost has the best in-sample F1 but worse validation AUC
        exp["xgboost"]: pd.DataFrame([{"run_id": "xgb", "metrics.val_roc_auc": 0.71, "metrics.training_f1_score": 0.99}]),
        exp["lightgbm"]: pd.DataFrame([{"run_id": "lgb", "metrics.val_roc_auc": 0.80, "metrics.training_f1_score": 0.70}]),
        exp["catboost"]: pd.DataFrame([{"run_id": "old", "metrics.training_f1_score": 0.95}]),  # legacy run, no val metric
    }
    _fake_mlflow(monkeypatch, runs)
    ti = _TI()
    assert dag_module.find_best_model(ti=ti, dag_run=None) == "lgb"
    assert ti.pushed["best_model_type"] == "lightgbm"
    assert ti.pushed["best_val_roc_auc"] == pytest.approx(0.80)


def test_find_best_model_fails_loudly_without_validation_metric(dag_module, monkeypatch):
    exp = dag_module.MODELS["xgboost"]["experiment"]
    _fake_mlflow(monkeypatch, {exp: pd.DataFrame([{"run_id": "old", "metrics.training_f1_score": 0.99}])})
    with pytest.raises(RuntimeError, match="val_roc_auc"):
        dag_module.find_best_model(ti=_TI(), dag_run=None)


def test_register_challenger_never_assigns_champion(dag_module, monkeypatch):
    client = MagicMock()
    client.get_model_version_by_alias.return_value = SimpleNamespace(version="3", run_id="champ-run")
    client.get_run.return_value = SimpleNamespace(data=SimpleNamespace(metrics={"val_roc_auc": 0.75}))
    fake = _fake_mlflow(monkeypatch, client=client)
    ti = _TI({"best_run_id": "lgb", "best_model_type": "lightgbm", "best_val_roc_auc": 0.80})

    assert dag_module.register_challenger(ti=ti) == "7"
    fake.register_model.assert_called_once_with(model_uri="runs:/lgb/lightgbm_churn", name="customer_churn_model")
    aliases = [c.args[1] for c in client.set_registered_model_alias.call_args_list]
    assert aliases == ["challenger"]
    tags = {c.args[2]: c.args[3] for c in client.set_model_version_tag.call_args_list}
    assert tags["champion_comparison"] == "better"
    assert tags["promotion"] == "pending_manual_approval"


def test_evaluate_uses_holdout_and_fails_when_eval_fails(dag_module, monkeypatch, tmp_path):
    holdout = tmp_path / "holdout.parquet"
    holdout.write_bytes(b"x")
    monkeypatch.setattr(dag_module, "VALIDATION_DATA", str(holdout))
    calls = {}

    def fake_run(cmd, cwd, check, env):
        calls["cmd"] = cmd
        assert check is True
        raise dag_module.subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(dag_module.subprocess, "run", fake_run)
    ti = _TI({"best_run_id": "lgb", "best_model_type": "lightgbm"})
    with pytest.raises(dag_module.subprocess.CalledProcessError):
        dag_module.evaluate_best_model(ti=ti)
    assert calls["cmd"][calls["cmd"].index("--eval-data-path") + 1] == str(holdout)
    assert dag_module.TRAINING_DATA not in calls["cmd"]


def test_split_holdout_is_disjoint_by_customer(dag_module, monkeypatch, tmp_path):
    from src.tests.integration.synthetic import make_churn_data

    table = tmp_path / "processed.parquet"
    make_churn_data(500, seed=1).to_parquet(table, index=False)
    monkeypatch.delenv("CHURN_VALIDATION_DATA", raising=False)
    monkeypatch.setattr(dag_module, "FEATURE_TABLE", str(table))
    monkeypatch.setattr(dag_module, "TRAINING_DATA", str(tmp_path / "s" / "train.parquet"))
    monkeypatch.setattr(dag_module, "VALIDATION_DATA", str(tmp_path / "s" / "holdout.parquet"))
    dag_module.split_holdout()
    tr = pd.read_parquet(tmp_path / "s" / "train.parquet")
    ho = pd.read_parquet(tmp_path / "s" / "holdout.parquet")
    assert len(tr) + len(ho) == 500
    assert not set(tr["customer_id"]) & set(ho["customer_id"])
    assert 0.1 < len(ho) / 500 < 0.3
