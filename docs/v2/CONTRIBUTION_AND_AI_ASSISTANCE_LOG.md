# Contribution and AI-Assistance Log

This log separates **who produced what**, so that project-level results are never presented as individual work.

## 1. Legacy implementation (V1) — attribution from git history

| Period | Author (git) | Commits | Main content |
|---|---|---|---|
| 2025-12 → 2026-01 | ThuanNaN (upstream `aio2025-mlops-project01`) | 58 | Project skeleton: MLflow tracker/registry, evaluator, trainer for RF/DT/LR, Feast repository, serving API, Evidently module, EDA notebook, Kubernetes manifests, Prometheus/Grafana/Loki base |
| 2026-03-16 → 17 | HiTranh2504 | 2 | Re-executed the EDA notebook (cell sources unchanged), added the period-split script, changed local paths and the LR config, fixed the model registration URI (later lost in the team repository) |
| 2026-03 → 2026-05 | bappine (team repository `CNM_CHURN_RETURN`) | 17 | XGBoost/LightGBM/CatBoost, Kafka simulator, 4 Airflow DAGs, Iceberg/Nessie/Trino/Superset, Feast customer-id endpoint, Prometheus business metrics, Grafana dashboards, CI workflows, project report |

The upstream licence (`LICENSE`, Apache-2.0) and all history are preserved. V2 does not rewrite history.

## 2. V2 implementation (this branch) — AI-assisted

All V2 code, tests, experiments and documents on `feature/advanced-data-science-v2` were **produced with an AI coding assistant (Claude)**, working under the repository owner's instructions and review:

- `churn_v2/` (package, tests, notebooks, SQL, Spark), `docs/v2/`
- fixes to legacy files: `serving_pipeline/`, `model_pipeline/src/`, `infra/docker/airflow/dags/churn_retraining_dag.py`, `.github/workflows/`

The commits carry a `Co-Authored-By: Claude` trailer.

## 3. How to read authorship in this repository

| Category | What belongs here | Evidence |
|---|---|---|
| Original team project (V1) | Upstream skeleton (ThuanNaN); streaming, lakehouse, DAGs, CI and report (team member bappine); 2 small commits by HiTranh2504 | git history up to `fa4de5b` |
| V2 AI-assisted development | All of `churn_v2/`, `docs/v2/`, legacy fixes, governance policy v2, CI hardening, dependency remediation, produced with an AI coding assistant under the repository owner's direction | commits with the `Co-Authored-By: Claude` trailer |
| Project-level results | Everything in `docs/v2/results/` | result files + automated tests |

Project-level results are results of the project as a whole. They are not claims of individual authorship of any specific module.
