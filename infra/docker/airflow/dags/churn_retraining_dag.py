"""
DAG: churn_retraining_pipeline
Schedule : weekly, Sunday midnight (0 0 * * 0)
           (also supports manual trigger / TriggerDagRunOperator from churn_feature_pipeline)

Flow:
                     train_logistic_regression ─┐
                     train_decision_tree        │
  split_holdout ───► train_random_forest        ├─► find_best_model ─► evaluate_best_model ─► register_challenger
                     train_xgboost              │
                     train_lightgbm             │
                     train_catboost             ─┘

Data separation
---------------
* ``split_holdout`` splits the processed feature table into TRAINING_DATA
  (used by every train_* task; the trainer further splits it 64/16/20 into
  train / validation / test) and VALIDATION_DATA, an external hold-out used
  only by ``evaluate_best_model``. The split is a deterministic hash of
  ``customer_id``, so the two files are disjoint by customer; the task fails
  if any customer appears in both. If you point VALIDATION_DATA at another
  file (env ``CHURN_VALIDATION_DATA``) it MUST be disjoint from the training
  data, otherwise the evaluation gate is optimistic.
* ``find_best_model`` ranks candidates by ``val_roc_auc`` (the trainer's
  validation split), never by in-sample metrics. It fails loudly if no run
  logged ``val_roc_auc``.

Promotion policy
----------------
* ``evaluate_best_model`` runs eval.py with ``--validate-thresholds``; eval.py
  exits non-zero on failure, so this task fails and ``register_challenger``
  does not run (default ``all_success`` trigger rule).
* ``register_challenger`` registers the model and sets alias ``challenger``
  only. It records a comparison against the current ``champion`` but NEVER
  assigns ``champion``. Promotion is manual (see
  model_pipeline/src/scripts/register_model.py: ``approve`` then ``promote``).

Requires volumes in docker-compose:
  - ../../../model_pipeline:/opt/model_pipeline
  - ../../../data-pipeline:/opt/data-pipeline

The module imports only the standard library and Airflow at parse time;
mlflow / pandas are imported inside the task callables.
"""

import os
import subprocess
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.python import PythonOperator

# ── Paths inside the Airflow worker container ─────────────────────────────────
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_PIPELINE = "/opt/model_pipeline"
DATA_PIPELINE = "/opt/data-pipeline"
FEATURE_TABLE = (
    f"{DATA_PIPELINE}/churn_feature_store/churn_features/"
    "feature_repo/data/processed_churn_data.parquet"
)
SPLIT_DIR = os.environ.get("CHURN_SPLIT_DIR", f"{DATA_PIPELINE}/churn_feature_store/splits")
TRAINING_DATA = os.environ.get("CHURN_TRAINING_DATA", f"{SPLIT_DIR}/training_data.parquet")
# Hold-out file for the evaluation gate. MUST be disjoint from TRAINING_DATA.
VALIDATION_DATA = os.environ.get("CHURN_VALIDATION_DATA", f"{SPLIT_DIR}/validation_holdout.parquet")
HOLDOUT_FRACTION = float(os.environ.get("CHURN_HOLDOUT_FRACTION", "0.2"))

REGISTERED_MODEL_NAME = "customer_churn_model"
SELECTION_METRIC = "val_roc_auc"
CHALLENGER_ALIAS = "challenger"
CHAMPION_ALIAS = "champion"

# ── Model metadata ─────────────────────────────────────────────────────────────
MODELS = {
    "logistic_regression": {
        "config": "src/config/logistic_regression.yaml",
        "experiment": "test_churn_prediction_logistic_v1.1",
        "artifact": "logistic_regression_churn",
    },
    "decision_tree": {
        "config": "src/config/decision_tree.yaml",
        "experiment": "test_churn_prediction_decision_tree_v1.1",
        "artifact": "decision_tree_churn",
    },
    "random_forest": {
        "config": "src/config/random_forest.yaml",
        "experiment": "test_churn_prediction_random_forest_v1.1",
        "artifact": "random_forest_churn",
    },
    "xgboost": {
        "config": "src/config/xgboost.yaml",
        "experiment": "test_churn_prediction_xgboost_v1.1",
        "artifact": "xgboost_churn",
    },
    "lightgbm": {
        "config": "src/config/lightgbm.yaml",
        "experiment": "test_churn_prediction_lightgbm_v1.1",
        "artifact": "lightgbm_churn",
    },
    "catboost": {
        "config": "src/config/catboost.yaml",
        "experiment": "test_churn_prediction_catboost_v1.1",
        "artifact": "catboost_churn",
    },
}


# ── Python callables ───────────────────────────────────────────────────────────

def split_holdout(**context):
    """Write disjoint TRAINING_DATA / VALIDATION_DATA files from the feature table.

    Rows are assigned by a stable hash of customer_id (same customer -> same
    side on every run), so the hold-out never overlaps the training data.
    """
    import hashlib

    import pandas as pd

    if os.environ.get("CHURN_VALIDATION_DATA") and os.environ.get("CHURN_TRAINING_DATA"):
        print("[INFO] Using externally provided CHURN_TRAINING_DATA / CHURN_VALIDATION_DATA; skipping split")
        _assert_disjoint(pd.read_parquet(TRAINING_DATA), pd.read_parquet(VALIDATION_DATA))
        return

    df = pd.read_parquet(FEATURE_TABLE)
    if "customer_id" not in df.columns:
        raise RuntimeError("Feature table has no customer_id column; cannot build a disjoint hold-out")

    def bucket(cid) -> float:
        digest = hashlib.sha256(str(cid).encode("utf-8")).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF

    is_holdout = df["customer_id"].map(bucket) < HOLDOUT_FRACTION
    train_df, holdout_df = df[~is_holdout], df[is_holdout]
    _assert_disjoint(train_df, holdout_df)
    if holdout_df.empty or train_df.empty:
        raise RuntimeError(f"Degenerate split: train={len(train_df)} holdout={len(holdout_df)}")

    os.makedirs(os.path.dirname(TRAINING_DATA), exist_ok=True)
    os.makedirs(os.path.dirname(VALIDATION_DATA), exist_ok=True)
    train_df.to_parquet(TRAINING_DATA, index=False)
    holdout_df.to_parquet(VALIDATION_DATA, index=False)
    print(f"[INFO] train={len(train_df)} rows -> {TRAINING_DATA}; holdout={len(holdout_df)} rows -> {VALIDATION_DATA}")


def _assert_disjoint(train_df, holdout_df):
    if "customer_id" not in train_df.columns or "customer_id" not in holdout_df.columns:
        raise RuntimeError("customer_id column required to verify train/hold-out disjointness")
    overlap = set(train_df["customer_id"].astype(str)) & set(holdout_df["customer_id"].astype(str))
    if overlap:
        raise RuntimeError(f"{len(overlap)} customer_id(s) appear in both training and validation data")


def find_best_model(**context):
    """
    Query MLflow for the best run among the training experiments created in
    the last 3 hours, ranked by the VALIDATION metric ``val_roc_auc``.
    Runs without that metric (e.g. produced by the old trainer) are skipped;
    if no run has it the task fails. Pushes run_id + model_type to XCom.
    """
    import math

    import mlflow  # imported here so Airflow scheduler can parse DAG without mlflow installed

    mlflow.set_tracking_uri(MLFLOW_URI)

    dag_run = context.get("dag_run")
    logical_date = getattr(dag_run, "logical_date", None)
    if logical_date is None:
        from datetime import timezone

        logical_date = datetime.now(timezone.utc)

    cutoff_ms = int((logical_date - timedelta(hours=3)).timestamp() * 1000)
    metric_col = f"metrics.{SELECTION_METRIC}"

    best_run_id: str | None = None
    best_score = -math.inf
    best_model_type = None
    runs_without_metric = []

    for model_type, meta in MODELS.items():
        try:
            runs = mlflow.search_runs(
                experiment_names=[meta["experiment"]],
                filter_string=(
                    "tags.task = 'churn_prediction' and "
                    f"attributes.start_time >= {cutoff_ms} "
                    "and attributes.status = 'FINISHED'"
                ),
                order_by=[f"{metric_col} DESC"],
                max_results=1,
            )
        except Exception as exc:
            print(f"[WARN] Could not search experiment {meta['experiment']}: {exc}")
            continue

        if runs.empty:
            print(f"[INFO] No finished runs found for {model_type}")
            continue

        run = runs.iloc[0]
        raw = run.get(metric_col) if metric_col in runs.columns else None
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            runs_without_metric.append(f"{model_type}:{run['run_id']}")
            print(f"[WARN] {model_type} run {run['run_id']} has no {SELECTION_METRIC}; skipped")
            continue

        score = float(raw)
        print(f"[INFO] {model_type}: {SELECTION_METRIC}={score:.4f}  run_id={run['run_id']}")
        if score > best_score:
            best_score = score
            best_run_id = run["run_id"]
            best_model_type = model_type

    if best_run_id is None:
        raise RuntimeError(
            f"No finished training run with metric '{SELECTION_METRIC}' found "
            f"(runs missing the metric: {runs_without_metric or 'none'}). "
            "Training runs must log validation metrics (model_pipeline trainer >= 3-way split)."
        )

    print(f"[INFO] Best model: {best_model_type}  {SELECTION_METRIC}={best_score:.4f}  run_id={best_run_id}")
    context["ti"].xcom_push(key="best_run_id", value=best_run_id)
    context["ti"].xcom_push(key="best_val_roc_auc", value=best_score)
    context["ti"].xcom_push(key="best_model_type", value=best_model_type)
    return best_run_id


def evaluate_best_model(**context):
    """
    Run eval.py for the best model on the hold-out VALIDATION_DATA (disjoint
    from TRAINING_DATA). eval.py exits non-zero when thresholds are not met;
    ``check=True`` turns that into a task failure, which blocks registration.
    """
    run_id = context["ti"].xcom_pull(task_ids="find_best_model", key="best_run_id")
    model_type = context["ti"].xcom_pull(task_ids="find_best_model", key="best_model_type")
    config_path = MODELS[model_type]["config"]

    if not os.path.exists(VALIDATION_DATA):
        raise FileNotFoundError(f"Hold-out validation data not found: {VALIDATION_DATA}")

    env = {
        **os.environ,
        "PYTHONPATH": MODEL_PIPELINE,
        "MLFLOW_TRACKING_URI": MLFLOW_URI,
    }

    cmd = [
        sys.executable,
        "src/scripts/eval.py",
        "--config", config_path,
        "--run-id", run_id,
        "--eval-data-path", VALIDATION_DATA,
        "--validate-thresholds",
    ]

    print(f"[INFO] Evaluating {model_type} run_id={run_id} on hold-out {VALIDATION_DATA}")
    subprocess.run(cmd, cwd=MODEL_PIPELINE, check=True, env=env)


def register_challenger(**context):
    """
    Register the evaluated model and set alias 'challenger' (never 'champion').

    The challenger's validation metric is compared with the current champion's
    and the outcome is recorded as model-version tags for the human reviewer.
    Promotion to champion is a separate manual step (register_model.py
    approve + promote).
    """
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.MlflowClient()

    run_id = context["ti"].xcom_pull(task_ids="find_best_model", key="best_run_id")
    model_type = context["ti"].xcom_pull(task_ids="find_best_model", key="best_model_type")
    challenger_score = context["ti"].xcom_pull(task_ids="find_best_model", key="best_val_roc_auc")
    artifact_name = MODELS[model_type]["artifact"]

    model_uri = f"runs:/{run_id}/{artifact_name}"
    print(f"[INFO] Registering {model_uri} as {REGISTERED_MODEL_NAME}")
    mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHALLENGER_ALIAS, mv.version)

    comparison = "no_champion"
    champion_score = None
    try:
        champ = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    except Exception:
        champ = None
    if champ is not None:
        champion_score = client.get_run(champ.run_id).data.metrics.get(SELECTION_METRIC)
        if champion_score is None:
            comparison = "champion_metric_missing"
        else:
            comparison = "better" if float(challenger_score) > float(champion_score) else "not_better"
        print(f"[INFO] champion v{champ.version} {SELECTION_METRIC}={champion_score} vs challenger {challenger_score}")

    tags = {
        "source_run": run_id,
        "model_type": model_type,
        SELECTION_METRIC: str(challenger_score),
        "champion_comparison": comparison,
        "champion_" + SELECTION_METRIC: str(champion_score),
        "holdout_evaluation": "passed",
        "promotion": "pending_manual_approval",
    }
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_MODEL_NAME, mv.version, key, value)

    print(
        f"[INFO] Registered v{mv.version} with alias '{CHALLENGER_ALIAS}' (comparison vs champion: {comparison}). "
        "Champion was NOT changed; promote manually via register_model.py approve/promote."
    )
    context["ti"].xcom_push(key="model_version", value=mv.version)
    return mv.version


# ── Helper to build training bash command ─────────────────────────────────────

def _train_cmd(model_type: str) -> str:
    meta = MODELS[model_type]
    return (
        f"cd {MODEL_PIPELINE} && "
        f"PYTHONPATH={MODEL_PIPELINE} "
        f"python src/scripts/train.py "
        f"--config {meta['config']} "
        f"--training-data-path {TRAINING_DATA} "
        "--run-name airflow_" + model_type + "_$(date -u +%Y%m%d_%H%M%S)"
    )


# ── DAG definition ─────────────────────────────────────────────────────────────
default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "email_on_failure": False,
}

with DAG(
    dag_id="churn_retraining_pipeline",
    default_args=default_args,
    description=(
        "Split hold-out, train 6 model families in parallel, select by validation ROC-AUC, "
        "evaluate on hold-out, register as challenger (manual promotion to champion)"
    ),
    schedule="0 0 * * 0",   # weekly – Sunday midnight UTC
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["training", "mlflow", "retraining"],
) as dag:

    split = PythonOperator(
        task_id="split_holdout",
        python_callable=split_holdout,
    )

    train_tasks = {
        model_type: BashOperator(
            task_id=f"train_{model_type}",
            bash_command=_train_cmd(model_type),
        )
        for model_type in MODELS
    }

    find_best = PythonOperator(
        task_id="find_best_model",
        python_callable=find_best_model,
    )

    evaluate_best = PythonOperator(
        task_id="evaluate_best_model",
        python_callable=evaluate_best_model,
    )

    # Default trigger rule (all_success): runs only if evaluation passed.
    register_best = PythonOperator(
        task_id="register_challenger",
        python_callable=register_challenger,
    )

    for train_task in train_tasks.values():
        split >> train_task >> find_best

    find_best >> evaluate_best >> register_best
