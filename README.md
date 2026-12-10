# Customer Churn Prediction V2 — Leakage-Safe Data Science & End-to-End MLOps

> **V2 (branch `feature/advanced-data-science-v2`)** adds a rigorously evaluated data-science layer (`churn_v2/`) on top of the original team MLOps system (documented further below as *V1*). All V2 numbers come from files in [`docs/v2/results/`](docs/v2/results/) produced by the committed code. V2 was implemented with AI assistance; see [`docs/v2/CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md`](docs/v2/CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md).

## V2 at a glance

| | |
|---|---|
| **Business problem** | Rank customers by churn risk for a retention campaign. Missed churners are assumed to cost 5× a wasted contact; this is an illustrative assumption and is documented. |
| **ML problem** | Binary classification on **cross-sectional snapshots** (no prediction timestamp), so this is not future churn forecasting. |
| **Data** | (1) Public Kaggle *customer-churn-data* (SHA-256 verified, not redistributed). (2) A project simulator with a **known true churn probability**. The two are evaluated separately. |
| **Key data finding** | The Kaggle training file is labelled by deterministic rules (e.g. Monthly contract, support calls > 5, age > 50 ⇒ 100% churn), and the testing file follows different rules. In-distribution AUC ≈ 1.0 is therefore an artefact; the testing file is used as an **external distribution-shift test**. |
| **Protocol** | 60/15/10/15 train / validation / calibration / locked test with hash manifests. CV, HPO and feature selection on train only; selection, early stopping, calibration choice and threshold on validation; test opened once through `TestSetGuard`. ([protocol](docs/v2/EXPERIMENTAL_PROTOCOL.md)) |
| **Tests** | 112 automated tests pass (churn_v2 53, serving 29, legacy model pipeline 30); CI on PR #16 green except the pre-existing dependency-vulnerability check (see release report). |

## Verified results

| Result | Value | Source |
|---|---|---|
| Simulated track, locked test (Logistic Regression) | ROC-AUC **0.6668** [0.658, 0.675] vs finite-sample Bayes reference 0.6674 (paired difference −0.0007, not significant); Brier 0.2254 vs 0.2251; ECE 0.009; mean \|p̂ − p_true\| **0.013** | `docs/v2/results/simulated/final_results.json` |
| Feature selection vs ground truth | L1-logistic selects exactly the 5 true signal features in every fold (Jaccard 1.00) at no AUC cost; MI selection is unstable (0.54) | `docs/v2/results/simulated/stage_features.csv` |
| Statistical tests vs ground truth | Mann–Whitney / χ² with Holm correction: 10/10 correct signal/noise decisions | `docs/v2/STATISTICAL_ANALYSIS_REPORT.md` |
| External shift (Kaggle model on the testing file) | AUC 1.000 internal → **0.658** external; ECE 0.0001 → **0.495**; mean predicted 0.969 vs observed 0.474 | `docs/v2/results/kaggle/final_results.json` |
| Label-free shift detection | Score PSI **1.21** (major); support_calls CSI 0.38, payment_delay CSI 0.27 → alert, "retrain challenger, do not auto-promote" | `docs/v2/results/kaggle/stability_summary.json` |
| Imbalance | Resampling/weighting gave no material AUC/PR-AUC gain (largest +0.0006); at 12.7% prevalence it doubled the Brier score; threshold moving achieves the same best F1 | `docs/v2/results/simulated/stage_imbalance.csv` |
| Drift stream (30 simulated days) | First alert on day 6; negative-control feature never alerts; AUC stable while ECE rises 0.013 → 0.083 | `docs/v2/results/simulated/monitoring_stream_daily.csv` |
| Simulation-based backtest | Rolling-window retraining keeps ECE 0.024 vs 0.063 for a frozen model (last 5 days) | `docs/v2/results/simulated/temporal_validation.json` |
| SQL / PySpark | SQL features = pandas (max diff 0.0); Spark Bronze→Gold = pandas (max diff 8.9e-16) | `docs/v2/results/sql/`, `results/spark_pipeline_results.json` |
| Serving (in-process, no network) | p50 23–26 ms per request; 1,000-record batch in 0.09–0.12 s; the 1,000-record limit is a configuration setting | `docs/v2/results/serving_benchmark_*.json` |

![Model comparison](docs/v2/figures/model_comparison.png)
![Calibration internal vs external](docs/v2/figures/calibration_internal_vs_external_kaggle.png)
![Monitoring stream](docs/v2/figures/monitoring_stream_simulated.png)

## Methodology map

| Topic | Report |
|---|---|
| Dataset, quality, dictionary | [DATASET_CARD](docs/v2/DATASET_CARD.md) · [DATA_QUALITY_REPORT](docs/v2/DATA_QUALITY_REPORT.md) · [DATA_DICTIONARY](docs/v2/DATA_DICTIONARY.md) |
| EDA & statistics | [EDA_REPORT](docs/v2/EDA_REPORT.md) · [STATISTICAL_ANALYSIS_REPORT](docs/v2/STATISTICAL_ANALYSIS_REPORT.md) · notebooks in `churn_v2/notebooks/` |
| Features | [FEATURE_ENGINEERING_REPORT](docs/v2/FEATURE_ENGINEERING_REPORT.md) · [FEATURE_SELECTION_REPORT](docs/v2/FEATURE_SELECTION_REPORT.md) |
| Modelling | [MODEL_TRAINING_REPORT](docs/v2/MODEL_TRAINING_REPORT.md) · [HYPERPARAMETER_OPTIMIZATION_REPORT](docs/v2/HYPERPARAMETER_OPTIMIZATION_REPORT.md) · [MODEL_COMPARISON_REPORT](docs/v2/MODEL_COMPARISON_REPORT.md) |
| Evaluation, calibration, thresholds | [MODEL_EVALUATION_REPORT](docs/v2/MODEL_EVALUATION_REPORT.md) · [MODEL_CALIBRATION_REPORT](docs/v2/MODEL_CALIBRATION_REPORT.md) · [CLASS_IMBALANCE_AND_THRESHOLD_REPORT](docs/v2/CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md) |
| XAI & fairness | [EXPLAINABLE_AI_REPORT](docs/v2/EXPLAINABLE_AI_REPORT.md) · [MODEL_FAIRNESS_REPORT](docs/v2/MODEL_FAIRNESS_REPORT.md) |
| Stability, drift, stress, temporal | [MODEL_STABILITY_REPORT](docs/v2/MODEL_STABILITY_REPORT.md) · [DRIFT_MONITORING_REPORT](docs/v2/DRIFT_MONITORING_REPORT.md) · [STRESS_TEST_REPORT](docs/v2/STRESS_TEST_REPORT.md) · [TEMPORAL_VALIDATION_AND_BACKTESTING_REPORT](docs/v2/TEMPORAL_VALIDATION_AND_BACKTESTING_REPORT.md) |
| SQL, Spark, Feature Store | [SQL_ANALYTICS_REPORT](docs/v2/SQL_ANALYTICS_REPORT.md) · [PYSPARK_DATA_PROCESSING_REPORT](docs/v2/PYSPARK_DATA_PROCESSING_REPORT.md) · [FEATURE_STORE_VALIDATION_REPORT](docs/v2/FEATURE_STORE_VALIDATION_REPORT.md) |
| Governance | [MODEL_CARD](docs/v2/MODEL_CARD.md) · [MODEL_VALIDATION_REPORT](docs/v2/MODEL_VALIDATION_REPORT.md) · [MODEL_APPROVAL_POLICY](docs/v2/MODEL_APPROVAL_POLICY.md) · [MODEL_RISK_REGISTER](docs/v2/MODEL_RISK_REGISTER.md) · [MODEL_LIMITATIONS](docs/v2/MODEL_LIMITATIONS.md) |
| Architecture, serving, tests | [SYSTEM_ARCHITECTURE_V2](docs/v2/SYSTEM_ARCHITECTURE_V2.md) · [SERVING_VALIDATION_AND_SECURITY_REPORT](docs/v2/SERVING_VALIDATION_AND_SECURITY_REPORT.md) · [TEST_AND_VALIDATION_REPORT](docs/v2/TEST_AND_VALIDATION_REPORT.md) |
| Summary & limits | [FINAL_EXPERIMENTAL_REPORT](docs/v2/FINAL_EXPERIMENTAL_REPORT.md) · [KNOWN_LIMITATIONS](docs/v2/KNOWN_LIMITATIONS.md) · [CHANGELOG_V2](docs/v2/CHANGELOG_V2.md) |
| Release & security | [FINAL_PROJECT_CLOSURE_REPORT](docs/v2/FINAL_PROJECT_CLOSURE_REPORT.md) · [FINAL_RELEASE_VALIDATION_REPORT](docs/v2/FINAL_RELEASE_VALIDATION_REPORT.md) · dependency remediation in PR #17 (`DEPENDENCY_SECURITY_REMEDIATION_REPORT.md` on branch `security/dependency-remediation`) |

## Reproduce — three execution profiles

Commands below were executed on Windows 11 with Git Bash and Python 3.11 (on Linux/macOS use `.venv/bin/python`). The "Tested" column states exactly how each was verified.

| Profile | Prerequisites | Resources (measured unless marked) | Expected output |
|---|---|---|---|
| A — Quick Start | Python 3.11, `uv` | venv ≈ 1.8 GB disk; < 1 GB RAM; ≈ 2 s run | `quickstart_summary.json` (simulated AUC ≈ 0.65, ECE, demo predictions) and `quickstart_bundle.joblib` in the temp dir |
| B — Data Science | A + the Kaggle files (user download) + Java 17 for Spark | data 29 MB, artifacts 35 MB, venv 1.8 GB; ≈ 1.5–2.5 h on a 6-core / 23 GB laptop | regenerates `docs/v2/results/**` (e.g. simulated `final_results.json` test AUC 0.6668, Kaggle external AUC 0.658) |
| C — Full stack | Docker Desktop (WSL2), Compose v2.17+ | **estimate, not measured:** ≥ 12–16 GB free RAM, ≥ 20 GB free disk for images and volumes | running services (see `docs/v2/FINAL_PROJECT_CLOSURE_REPORT.md` §D) |

### Profile A — Quick Start (≈ 20 s install from cache, ≈ 2 s run; no downloads, no Docker)

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r churn_v2/requirements-lock.txt
uv pip install --python .venv/Scripts/python.exe --no-deps -e churn_v2
.venv/Scripts/python.exe -m churn_v2.pipelines.quickstart          # simulated data -> bundle -> demo predictions
cd churn_v2 && ../.venv/Scripts/python.exe -m pytest tests/unit -q   # 49 unit tests
```
*Tested:* in a fresh clone and fresh venv created from `requirements-lock.txt` (2026-12-10). Install took 17 s with a warm uv cache, quickstart 1.4 s, 49 unit tests passed. Quickstart metrics are on a small controlled **simulated** dataset; they are not the campaign results.

### Profile B — Data Science Reproduction (≈ 1.5–2.5 h on a 6-core laptop)

```bash
# Kaggle files: placed in the kagglehub cache via kagglehub.dataset_download("mohamed444ashraf/customer-churn-data"),
# or point CHURN_V2_KAGGLE_DIR at a folder with the two CSVs. SHA-256 is enforced by the loader.
python -m churn_v2.pipelines.prepare_data            # versioned datasets + split manifests
python -m churn_v2.pipelines.run_eda                 # EDA + statistical tests
for t in simulated kaggle; do
  python -m churn_v2.pipelines.experiments --track $t --stage all     # baseline, features, imbalance, hpo, select, calibrate, threshold, final
  python -m churn_v2.pipelines.post_model  --track $t --stage all     # explain, stability, stress, temporal, figures
  python -m churn_v2.governance.mlflow_adapter     --track $t          # MLflow lineage (local file store)
  python -m churn_v2.governance.deployment_review  --track $t          # Gates A-F eligibility review
done
python -m churn_v2.pipelines.metric_verification     # Bayes reference / ECE / bootstrap checks
PYSPARK_PYTHON=$(which python) python churn_v2/spark/spark_pipeline.py   # needs Java 17
cd churn_v2 && python -m pytest tests                # 53 tests incl. Spark parity
```
*Tested:* every command was run in this repository's environment on 2026-12-10, producing the files in `docs/v2/results/`. The experiment stages were run individually (`--stage baseline`, `features`, …), which is equivalent to `--stage all`. Note: `--stage final` opens the locked test; re-running it appends a second `final_evaluation` entry to the access log.

### Profile C — Full MLOps stack (Docker) — **NOT TESTED for V2**

The container stack (Kafka, Airflow, MinIO / Iceberg / Nessie / Trino, MLflow, Feast / Redis, FastAPI, Prometheus / Grafana / Loki) is started with the repository's existing scripts, `infra/docker/run.sh` (or `run.ps1`), and `serving_pipeline/docker-compose.yml`. **These were not executed during V2**, because the Docker daemon was not running on the development machine. See `docs/v2/FINAL_RELEASE_VALIDATION_REPORT.md` §D for the prerequisites and the smoke-test plan. The serving image and the simulator image **were built successfully in GitHub Actions** (build only, no push) on PR #16.

Details: [REPRODUCIBILITY_GUIDE](docs/v2/REPRODUCIBILITY_GUIDE.md). Dataset licence: not verified, so the data is not redistributed. Exact dependency versions: `churn_v2/requirements-lock.txt`.

## Serving API (V2 response)

```bash
curl -X POST localhost:8000/predict/ -H "Content-Type: application/json" -d '{"Age":30,"Gender":"Female","Tenure":39,"Usage_Frequency":14,"Support_Calls":5,"Payment_Delay":18,"Subscription_Type":"Standard","Contract_Length":"Annual","Total_Spend":932.0,"Last_Interaction":17}'
# -> {"probability_churn": ..., "predicted_class": 0|1, "confidence": ..., "threshold": ..., "model_source": "...", "model_version": "..."}
```
Set `CHURN_V2_BUNDLE_PATH` to a `final_bundle.joblib`. Batch responses report per-record status, and failed records are never defaulted to "no churn".

## Limitations (short)

No real customer data; no real timestamps (temporal validation is simulation-based); the Docker/Kafka/Airflow/Trino/Feast stack and the GitHub Actions workflows were **not executed** for V2; SQL ran on DuckDB; fairness metrics are descriptive. See [KNOWN_LIMITATIONS](docs/v2/KNOWN_LIMITATIONS.md). This is **not** a credit-scoring project.

## Attribution & licence

Original MLOps system: upstream `aio2025-mlops-project01` (ThuanNaN) and the CNM team repository (see git history). Licensed under Apache-2.0 ([LICENSE](LICENSE)). The Kaggle dataset is not redistributed here; obtain it from Kaggle under its own terms.

---

# V1 documentation (original team system)

# MLOps End-to-End: Customer Churn Prediction System

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![MLflow](https://img.shields.io/badge/MLflow-3.x-orange.svg)](https://mlflow.org/)
[![Airflow](https://img.shields.io/badge/Airflow-3.1.1-017CEE.svg)](https://airflow.apache.org/)
[![Feast](https://img.shields.io/badge/Feast-0.58-red.svg)](https://feast.dev/)
[![Kafka](https://img.shields.io/badge/Kafka-KRaft-231F20.svg)](https://kafka.apache.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://www.docker.com/)
[![CI](https://github.com/alantrungduong/customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Docker Build](https://github.com/alantrungduong/customer-churn-prediction/actions/workflows/docker-build.yml/badge.svg)](.github/workflows/docker-build.yml)
[![Security](https://github.com/alantrungduong/customer-churn-prediction/actions/workflows/security-scan.yml/badge.svg)](.github/workflows/security-scan.yml)

He thong MLOps end-to-end du doan customer churn, bao gom toan bo vong doi: sinh du lieu, lakehouse, feature store, huan luyen lai mo hinh va serving.

> **CI/CD**: Pipeline tự động (lint, unit/integration tests, build Docker, security scan với Trivy) chạy trên GitHub Actions. Xem chi tiết tại [.github/workflows/README.md](.github/workflows/README.md).

---

## Architecture

```
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                          DATA INGESTION                                     │
 │                                                                             │
 │   [DAG: data_simulator]  schedule: 23:45 UTC daily                         │
 │                                                                             │
 │   simulate.py                                                               │
 │   (sinh ~5 000 records/ngay)  ──►  Kafka                                   │
 │                                    topic: churn.raw.events                 │
 │                                    (3-node KRaft cluster)                  │
 └────────────────────────────────────┬────────────────────────────────────────┘
                                      │ kafka_to_bronze
                                      ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                          LAKEHOUSE  (Apache Iceberg + Nessie + MinIO)       │
 │                                                                             │
 │   [DAG: lakehouse_etl]  schedule: 00:00 UTC daily                          │
 │                                                                             │
 │   Bronze                  Silver                  Gold                     │
 │   bronze.customer_events  silver.customers         gold.churn_features      │
 │   (raw append-only)  ──►  (dedup + validate)  ──►  (feature engineering)   │
 │                                                         │                  │
 │                                              ┌──────────┴──────────┐       │
 │                                              ▼                     ▼       │
 │                                    export parquet           Trino query    │
 │                                    processed_churn_         (Superset      │
 │                                    data.parquet             dashboards)    │
 └──────────────────────────────────────────────┬──────────────────────────────┘
                                                │ TriggerDagRunOperator
          ┌─────────────────────────────────────┴─────────────────────────────┐
          │                                                                   │
          ▼                                                                   ▼
 ┌────────────────────────┐                               ┌───────────────────────────┐
 │  FEATURE STORE         │                               │  MODEL PIPELINE           │
 │                        │                               │                           │
 │  [DAG: churn_feature_  │                               │  [DAG: churn_retraining_  │
 │   pipeline]            │                               │   pipeline]               │
 │  schedule: 00:30 daily │                               │  schedule: Sunday 00:00   │
 │                        │                               │  (+ manual trigger)       │
 │  feast apply           │                               │                           │
 │  feast materialize ──► Redis                           │  train (parallel):        │
 │  (online store)        │                               │  ├─ logistic_regression   │
 │                        │                               │  ├─ decision_tree         │
 └────────────────────────┘                               │  ├─ random_forest         │
                                                          │  ├─ xgboost               │
                                                          │  ├─ lightgbm              │
                                                          │  └─ catboost              │
                                                          │        │                  │
                                                          │        ▼                  │
                                                          │  find_best_model (F1)     │
                                                          │        │                  │
                                                          │        ▼                  │
                                                          │  evaluate_best_model      │
                                                          │        │                  │
                                                          │        ▼                  │
                                                          │  register_champion ──► MLflow Registry
                                                          │  models:/customer_churn_model@champion
                                                          └───────────────────────────┘

 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                          SERVING PIPELINE                                   │
 │                                                                             │
 │   Gradio UI  (port 7860)                                                   │
 │       │                                                                     │
 │       ├──► POST /predict/          (full feature payload)                  │
 │       │         │                                                           │
 │       │         ▼                                                           │
 │       │      FastAPI (port 8000)                                            │
 │       │         │                                                           │
 │       │         ▼                                                           │
 │       │    Champion model  ──►  { "churn": 0 | 1 }                         │
 │       │   (MLflow Registry)                                                 │
 │       │                                                                     │
 │       ├──► POST /predict/by-customer-id   (customer_id only)               │
 │       │         │                                                           │
 │       │         ▼                                                           │
 │       │      FastAPI ──► Feast online store ──► Redis                      │
 │       │         │         (feature lookup by customer_id)                  │
 │       │         ▼                                                           │
 │       │    Champion model  ──►  { "churn": 0 | 1 }                         │
 │       │                                                                     │
 │       └──► POST /predict/batch    (up to 1000 records via CSV/JSON)        │
 │                 │                                                           │
 │                 ▼                                                           │
 │            FastAPI  ──►  [{ "churn": 0|1 }, ...]                           │
 │                                                                             │
 │   /metrics  ──► Prometheus ──► Grafana  (request count, latency, Feast     │
 │                                          lookup success/error rate)        │
 │   /monitor/drift  ──► Evidently drift report (production vs baseline)      │
 └─────────────────────────────────────────────────────────────────────────────┘

 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                          MONITORING STACK                                   │
 │                                                                             │
 │   node_exporter  ──► Prometheus ──► Grafana                                │
 │   statsd-exporter (Airflow metrics via UDP 8125)                           │
 │   Promtail ──► Loki ──► Grafana (log aggregation)                         │
 │                                                                             │
 │   Dashboards:                                                               │
 │   ├─ Infrastructure Overview  (CPU, RAM, disk, network)                    │
 │   ├─ Observability Overview   (FastAPI request rate, latency, error rate)  │
 │   ├─ Airflow Overview         (DAG run count, scheduler heartbeat)         │
 │   └─ FastAPI Overview         (per-endpoint metrics)                       │
 └─────────────────────────────────────────────────────────────────────────────┘

 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                          CI/CD  (GitHub Actions)                            │
 │                                                                             │
 │   Push / PR to main or develop                                              │
 │         │                                                                   │
 │         ├──► ci.yml          Lint (ruff + black) + Unit tests               │
 │         │                    trigger: moi push / PR                         │
 │         │                                                                   │
 │         ├──► model-tests.yml  Integration tests (MLflow + MinIO that)       │
 │         │                    trigger: khi model_pipeline/ thay doi          │
 │         │                    schedule: Thu Hai 02:00 UTC hang tuan          │
 │         │                                                                   │
 │         ├──► docker-build.yml  Build & push 3 images len ghcr.io            │
 │         │    ├─ churn-serving-api    (serving_pipeline/Dockerfile)          │
 │         │    ├─ churn-serving-ui     (serving_pipeline/Dockerfile.ui)       │
 │         │    └─ churn-data-simulator (data-simulator/Dockerfile)            │
 │         │    trigger: push len main hoac tag v*.*.*                         │
 │         │    tag: latest | branch | sha-<short> | semver                    │
 │         │                                                                   │
 │         └──► security-scan.yml  Trivy scan CRITICAL+HIGH CVEs               │
 │              ├─ fs-scan   : quet toan bo source + dependencies              │
 │              └─ image-scan: quet 3 Docker images                            │
 │              trigger: moi push / PR + hang ngay 04:00 UTC                  │
 │              output: SARIF upload len GitHub Security tab                   │
 └─────────────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```text
aio2025-mlops-project01/
├── data-simulator/
│   └── simulate.py               # Sinh du lieu churn, publish len Kafka
│
├── data-pipeline/
│   └── churn_feature_store/
│       └── churn_features/
│           └── feature_repo/
│               ├── feature_store.yaml   # Feast config (Redis online store)
│               ├── churn_entities.py
│               ├── churn_features.py
│               └── data/
│                   └── processed_churn_data.parquet  # Output cua lakehouse_etl
│
├── model_pipeline/
│   └── src/
│       ├── config/               # YAML config cho tung model
│       │   ├── catboost.yaml
│       │   ├── lightgbm.yaml
│       │   ├── xgboost.yaml
│       │   ├── random_forest.yaml
│       │   ├── decision_tree.yaml
│       │   └── logistic_regression.yaml
│       ├── model/
│       │   └── xgboost_trainer.py  # GenericBinaryClassifierTrainer (6 models)
│       ├── mlflow_utils/
│       │   └── experiment_tracker.py
│       └── scripts/
│           ├── train.py
│           └── eval.py
│
├── serving_pipeline/
│   ├── api/
│   │   ├── main.py               # FastAPI app + Prometheus middleware
│   │   ├── routers/
│   │   │   ├── predict.py        # /predict/, /predict/by-customer-id, /predict/batch
│   │   │   ├── health.py         # /health/
│   │   │   └── monitor.py        # /monitor/drift
│   │   ├── schemas.py
│   │   └── metrics.py            # Prometheus counters/histograms
│   ├── ui.py                     # Gradio UI
│   ├── load_model.py
│   ├── sample_retrieval.py       # Feast online feature lookup
│   ├── pre_processing.py
│   ├── Dockerfile
│   ├── Dockerfile.ui
│   ├── docker-compose.yml
│   ├── .env.example
│   └── test_batch.csv            # 20-row CSV de test /predict/batch
│
├── infra/
│   └── docker/
│       ├── mlflow/               # MLflow server + MySQL + MinIO
│       ├── kafka/                # 3-node Kafka KRaft cluster
│       ├── lakehouse/            # Nessie + Trino + Superset
│       ├── airflow/              # Airflow 3.1.1 CeleryExecutor + DAGs
│       │   ├── dags/
│       │   │   ├── data_simulator_dag.py
│       │   │   ├── lakehouse_etl_dag.py
│       │   │   ├── churn_feature_pipeline_dag.py
│       │   │   └── churn_retraining_dag.py
│       │   └── requirements.txt  # feast==0.58.0, mlflow>=2.16.0, numpy>=2.0.0
│       └── monitor/              # Prometheus + Grafana + Loki + StatsD + Promtail
│
├── start.ps1                     # One-command full system startup
├── cleanup.ps1                   # Full teardown + volume/image cleanup
└── workflow.md                   # Chi tiet luong chay thuc te
```

---

## Prerequisites

| Requirement | Version |
|---|---|
| Docker Desktop | 20.10+ (Docker Compose v2) |
| Python | 3.11 |
| RAM | 16 GB khuyen nghi |
| Disk | 20 GB+ free |
| OS | Windows 10/11 (PowerShell 7+) |

Tao Docker network dung chung (chi can chay 1 lan):

```powershell
docker network create aio-network
```

---

## Quick Start

```powershell
git clone https://github.com/ThuanNaN/aio2025-mlops-project01.git
cd aio2025-mlops-project01

docker network create aio-network

.\start.ps1
```

`start.ps1` chay 4 phase:

| Phase | Mo ta | Thoi gian uoc tinh |
|---|---|---|
| **1 - Infrastructure** | Build Airflow image, start tat ca Docker stacks, cho services san sang | 3-5 phut |
| **2 - Data Pipeline** | `data_simulator` → `lakehouse_etl` → `churn_feature_pipeline` | 10-15 phut |
| **3 - Model Pipeline** | Train 6 models song song, chon best F1, register champion | 10-30 phut |
| **4 - Serving** | Start FastAPI + Gradio UI | 1-2 phut |

**Fresh restart (xoa het va chay lai):**

```powershell
.\cleanup.ps1 -RemoveImages -Force
docker network create aio-network
.\start.ps1
```

**Skip cac phase da hoan thanh:**

```powershell
# Chi restart serving voi model hien tai
.\start.ps1 -SkipInfra -SkipData -SkipModel

# Chi chay lai tu Data Pipeline tro di
.\start.ps1 -SkipInfra
```

---

## Airflow DAGs

### DAG 1: `data_simulator`

**Schedule:** 23:45 UTC hang ngay

```
simulate_to_kafka  ──►  kafka_to_bronze
```

| Task | Mo ta |
|---|---|
| `simulate_to_kafka` | Sinh ~5 000 records khach hang, publish JSON vao Kafka topic `churn.raw.events` |
| `kafka_to_bronze` | Consume tu Kafka → parse → append vao Iceberg table `bronze.customer_events` |

---

### DAG 2: `lakehouse_etl`

**Schedule:** 00:00 UTC hang ngay

```
init_namespaces  ──►  bronze_to_silver  ──►  silver_to_gold  ──►  export_gold_parquet
                                                                           │
                                                              TriggerDagRunOperator
                                                                           │
                                                                           ▼
                                                              churn_feature_pipeline
```

| Task | Mo ta |
|---|---|
| `init_namespaces` | Tao Iceberg namespaces (bronze, silver, gold) tren Nessie neu chua co |
| `bronze_to_silver` | Dedup, validate, chuan hoa kieu du lieu → `silver.customers` |
| `silver_to_gold` | Feature engineering (tinh age_group, tenure_group, ...) → `gold.churn_features` |
| `export_gold_parquet` | Export Gold table ra `processed_churn_data.parquet` |

---

### DAG 3: `churn_feature_pipeline`

**Schedule:** 00:30 UTC hang ngay (hoac tu dong trigger boi `lakehouse_etl`)

```
feast_apply  ──►  feast_materialize_incremental
```

| Task | Mo ta |
|---|---|
| `feast_apply` | Ap dung schema Feast (entities + feature views) |
| `feast_materialize_incremental` | Load parquet moi nhat vao Redis online store theo `customer_id` |

---

### DAG 4: `churn_retraining_pipeline`

**Schedule:** 00:00 UTC Chu Nhat hang tuan (hoac trigger thu cong)

```
train_logistic_regression ─┐
train_decision_tree        │
train_random_forest        ├──►  find_best_model  ──►  evaluate_best_model  ──►  register_champion
train_xgboost              │
train_lightgbm             │
train_catboost             ─┘
```

| Task | Mo ta |
|---|---|
| `train_*` (x6) | Train 6 models song song, log metrics vao MLflow |
| `find_best_model` | Query MLflow lay run co `training_f1_score` cao nhat trong 3 gio qua |
| `evaluate_best_model` | Chay `eval.py` voi threshold validation (accuracy ≥ 0.8, F1 ≥ 0.8) |
| `register_champion` | Register model vao MLflow Registry, gan alias `champion` |

**Models duoc train:**

| Model | Config |
|---|---|
| Logistic Regression | `src/config/logistic_regression.yaml` |
| Decision Tree | `src/config/decision_tree.yaml` |
| Random Forest | `src/config/random_forest.yaml` |
| XGBoost | `src/config/xgboost.yaml` |
| LightGBM | `src/config/lightgbm.yaml` |
| CatBoost | `src/config/catboost.yaml` |

Model champion duoc serving qua URI: `models:/customer_churn_model@champion`

---

## Serving Pipeline

### API Endpoints

| Method | Endpoint | Mo ta |
|---|---|---|
| `GET` | `/health/` | Health check + model status |
| `POST` | `/predict/` | Predict tu full feature payload |
| `POST` | `/predict/by-customer-id` | Predict tu customer_id (lookup Feast/Redis) |
| `POST` | `/predict/batch` | Batch predict (toi da 1000 records) |
| `GET` | `/monitor/drift` | Evidently drift report (production vs baseline) |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/docs` | Swagger UI |

### Predict voi full payload

```bash
curl -X POST http://localhost:8000/predict/ \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35,
    "Gender": "Male",
    "Tenure": 24,
    "Usage_Frequency": 15,
    "Support_Calls": 2,
    "Payment_Delay": 5,
    "Subscription_Type": "Premium",
    "Contract_Length": "Annual",
    "Total_Spend": 500.0,
    "Last_Interaction": 10
  }'
```

Response:
```json
{ "churn": 0 }
```

### Predict by customer_id

```bash
curl -X POST http://localhost:8000/predict/by-customer-id \
  -H "Content-Type: application/json" \
  -d '{ "customer_id": "1776312653" }'
```

Yeu cau: `churn_feature_pipeline` phai chay truoc de Feast da materialize features vao Redis.

### Batch Predict

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '[
    {"Age":45,"Gender":"Male","Tenure":12,"Usage_Frequency":4,"Support_Calls":6,"Payment_Delay":20,"Subscription_Type":"Basic","Contract_Length":"Monthly","Total_Spend":300.5,"Last_Interaction":25},
    {"Age":28,"Gender":"Female","Tenure":36,"Usage_Frequency":18,"Support_Calls":1,"Payment_Delay":2,"Subscription_Type":"Premium","Contract_Length":"Annual","Total_Spend":850.0,"Last_Interaction":5}
  ]'
```

File CSV mau de test: `serving_pipeline/test_batch.csv` (20 records, da cover du cac profile khach hang).

---

## Service URLs

| Service | URL | Credentials |
|---|---|---|
| **Serving API** | http://localhost:8000/docs | - |
| **Gradio UI** | http://localhost:7860 | - |
| **MLflow** | http://localhost:5000 | - |
| **Airflow** | http://localhost:8080 | airflow / airflow |
| **MinIO Console** | http://localhost:9001 | minio / minio123 |
| **Nessie** | http://localhost:19120 | - |
| **Trino** | http://localhost:8090 | - |
| **Superset** | http://localhost:8088 | admin / admin |
| **Grafana** | http://localhost:3000 | admin / admin |
| **Prometheus** | http://localhost:9090 | - |

---

## Infrastructure Stacks

| Stack | Services | Ports |
|---|---|---|
| `mlflow/` | MLflow Server, MySQL, MinIO | 5000, 3306, 9000, 9001 |
| `kafka/` | broker-1, broker-2, broker-3 (KRaft) | 9092, 9192, 9292 |
| `lakehouse/` | Nessie (Iceberg catalog), Trino, Superset | 19120, 8090, 8088 |
| `airflow/` | Webserver, Scheduler, Worker, Redis, PostgreSQL | 8080 |
| `monitor/` | Prometheus, Grafana, Loki, Promtail, StatsD-exporter, node_exporter | 9090, 3000, 3100, 9102 |
| `serving_pipeline/` | FastAPI, Gradio UI | 8000, 7860 |

**Startup order:**

```
mlflow  →  lakehouse  →  kafka  →  monitor  →  airflow  →  serving
```

Tat ca services dung chung Docker network `aio-network`.

---

## Monitoring

### Grafana Dashboards

| Dashboard | Noi dung |
|---|---|
| **Infrastructure Overview** | CPU, RAM, disk I/O, network (node_exporter) |
| **Observability Overview** | FastAPI request rate, latency (p50/p95/p99), error rate, Feast lookup metrics |
| **Airflow Overview** | DAG run count, scheduler heartbeat, task success/failed |
| **FastAPI Overview** | Per-endpoint request count va latency |

### Evidently Drift Monitoring

```bash
curl http://localhost:8000/monitor/drift
```

So sanh phan phoi cua production data (ghi nhan khi co prediction) vs baseline training data.

### Superset

Ket noi truc tiep den Trino de query Iceberg tables:

- `bronze.customer_events` — du lieu raw tu Kafka
- `silver.customers` — du lieu da clean
- `gold.churn_features` — features cho model

---

## CI/CD Pipeline

He thong su dung **GitHub Actions** voi 4 workflows chay tu dong:

### Tong quan

```
Push / PR to main
        │
        ├──► ci.yml              Lint + Unit Tests          (moi push/PR)
        ├──► model-tests.yml     Integration Tests          (khi model_pipeline thay doi)
        ├──► docker-build.yml    Build & Push Docker images (khi push len main)
        └──► security-scan.yml   Trivy Security Scan        (moi push/PR + hang ngay)
```

---

### Workflow 1: CI — Lint & Unit Tests ([ci.yml](.github/workflows/ci.yml))

**Trigger:** Push hoac PR vao `main`, `develop`

```
lint (ruff + black)
        │
unit-tests (Python 3.11)
```

| Job | Noi dung |
|---|---|
| `lint` | `ruff check` toan bo 4 module + `black --check` kiem tra format |
| `unit-tests` | `pytest src/tests/unit` voi coverage report (upload artifact) |

- Concurrency: cancel run cu khi co run moi tren cung branch (`ci-${{ github.ref }}`)
- Coverage XML va JUnit XML duoc luu 14 ngay qua `upload-artifact`

---

### Workflow 2: Model Pipeline Integration Tests ([model-tests.yml](.github/workflows/model-tests.yml))

**Trigger:** Push/PR vao `main`, `develop` khi co thay doi trong `model_pipeline/`; lich hang tuan **Thu Hai 02:00 UTC**

```
Spin up MinIO (Docker service)
        │
Start MLflow tracking server (SQLite + MinIO S3)
        │
pytest src/tests/integration  (timeout 300s moi test)
```

| Chi tiet | Gia tri |
|---|---|
| MLflow backend | SQLite in-memory + MinIO bucket `mlflow` |
| Timeout moi test | 300 giay |
| Artifact giu lai | `junit-integration.xml` + `mlflow.log` (14 ngay) |

> Integration test chay tren MLflow + MinIO that (khong mock) de phat hien som loi tuong thich phien ban.

---

### Workflow 3: Build & Push Docker Images ([docker-build.yml](.github/workflows/docker-build.yml))

**Trigger:** Push len `main` hoac tag `v*.*.*` khi co thay doi trong `serving_pipeline/`, `data-simulator/`, `infra/docker/`

**3 images duoc build song song:**

| Image | Dockerfile | Registry |
|---|---|---|
| `churn-serving-api` | `serving_pipeline/Dockerfile` | `ghcr.io/<owner>/churn-serving-api` |
| `churn-serving-ui` | `serving_pipeline/Dockerfile.ui` | `ghcr.io/<owner>/churn-serving-ui` |
| `churn-data-simulator` | `data-simulator/Dockerfile` | `ghcr.io/<owner>/churn-data-simulator` |

**Tag strategy:**

| Tag | Dieu kien |
|---|---|
| `latest` | Push len `main` |
| `main` | Branch name |
| `sha-<short>` | Commit SHA |
| `v1.2.3` / `v1.2` | Tag semver `v*.*.*` |

- Cache layer: GitHub Actions cache (`type=gha`) per image, giam thoi gian build lap
- Chi push len GHCR khi **khong phai** PR (PR chi build de check, khong push)

---

### Workflow 4: Security Scan ([security-scan.yml](.github/workflows/security-scan.yml))

**Trigger:** Push/PR vao `main` + lich hang ngay **04:00 UTC**

**2 loai scan chay song song:**

| Job | Scan type | Quet gi |
|---|---|---|
| `fs-scan` | Filesystem | Toan bo source code + dependencies |
| `image-scan` | Container image | 3 Docker images (serving-api, serving-ui, data-simulator) |

- Tool: **Trivy v0.35.0** — quet CRITICAL va HIGH CVEs
- `ignore-unfixed: true` — bo qua loi chua co ban va
- Ket qua SARIF upload len **GitHub Security tab** (Code scanning alerts)
- Artifact `.sarif` luu 14 ngay

---

### Lich chay tu dong

| Workflow | Lich | Gio UTC |
|---|---|---|
| `model-tests.yml` | Hang tuan | Thu Hai 02:00 |
| `security-scan.yml` | Hang ngay | 04:00 |

---

### Chay lint local

```powershell
pip install ruff==0.6.9 black==24.10.0

# Kiem tra loi
ruff check model_pipeline serving_pipeline data-pipeline data-simulator

# Kiem tra format
black --check model_pipeline serving_pipeline data-pipeline data-simulator

# Tu dong fix format
black model_pipeline serving_pipeline data-pipeline data-simulator
```

---

## Key Design Decisions

- **Feast version alignment:** Airflow workers va API container deu dung `feast==0.58.0` voi `entity_key_serialization_version: 3` de dam bao Redis key format nhat quan.
- **Serving separation:** UI (Gradio) chi goi API, khong truy cap truc tiep Feast/Redis. Moi logic predict nam o FastAPI.
- **MLflow autolog:** `log_post_training_metrics=False, log_datasets=False` de tranh MLflow 3.x chay cross-validation ngam trong luc training (tiet kiem 30+ phut tren tap nho).
- **LightGBM early stopping:** Su dung `early_stopping(50)` callback kem voi `max_depth=6`, `num_leaves=31` de tranh overfitting (train 99% / test 58% neu khong co).
- **numpy 2.x compatibility:** Toan bo dependency chain (feast 0.58.0, pyiceberg>=0.8.0, mlflow>=2.16.0, pandas>=2.2.2, pyarrow>=16.0.0, scikit-learn>=1.5.0) da duoc align de su dung numpy>=2.0.0.
