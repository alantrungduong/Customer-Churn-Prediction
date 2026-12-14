# Known Limitations

| # | Limitation | Impact | What would resolve it |
|---|---|---|---|
| L1 | No real customer data. The Kaggle training file is rule-labelled; the simulated data is a known synthetic process | Results demonstrate methodology, not real-world predictive value | A real or realistic churn dataset with documented label definitions |
| L2 | No real timestamps, so out-of-time validation and backtesting are simulation-based only | No real temporal-generalisation evidence | A dataset with event / outcome dates |
| L3 | The Docker daemon was unavailable, so the Kafka / Airflow / Iceberg / Trino / Feast / Redis / MLflow server / Prometheus stack was **not executed**. Docker images were built (not run) in GitHub Actions on PR #16 | Infrastructure runtime behaviour unverified | Run `infra/docker/run.sh` and serving `docker compose up`, then execute the DAGs |
| L4 | SQL executed on DuckDB, not Trino | Engine portability assumed, not tested | Run `churn_v2/sql/queries.sql` against Trino |
| L5 | MLflow used with a local file store; registry approval is enforced by the CLI / local registry, not by server permissions | No server-side guarantee | MLflow server with permissions / webhooks |
| L6 | GitHub Actions ran on PR #16: all functional checks pass; the code-scanning (Trivy) check fails on dependency alerts that are pre-existing on `main`. The model_pipeline CI job pins xgboost 3.1.2 / sklearn 1.8 while local tests used 2.1.4 / 1.6.1 | Version skew between CI and local environments | Align CI pins with `churn_v2/requirements-lock.txt`; merge the dependency remediation (PR #17) after container validation |
| L7 | HPO budgets are wall-clock bounded and small; the two tracks ran concurrently | Other machines may complete different trial counts | Fixed-trial budgets on dedicated hardware |
| L8 | The Kaggle testing file was explored (concatenated) by the legacy V1 notebook, although never used for tuning | Not perfectly "untouched" historically | Disclosed; no V2 decision used it |
| L9 | Fairness diagnostics are descriptive, on synthetic data; no intersectional analysis | No compliance claim | Domain / legal review with real data |
| L10 | Concept drift is not detectable without labels; push alerting is not implemented | Monitoring stops at report status | Label feed + Alertmanager / Slack integration |
| L11 | The production log uses an in-process lock | Unsafe with multiple uvicorn workers | Per-worker logs or an external sink (e.g. Kafka topic) |
| L12 | Legacy dev credentials in `infra/k8s/*-secret.yaml` and defaults in scripts (`minio` / `minio123`) remain | Must not be used outside local development | Secret manager / sealed secrets |
| L13 | Windows Application Control forced older pins (xgboost 2.1.4, duckdb 1.1.3) | Versions differ from the legacy requirements | Re-test with current versions on an unrestricted machine |
| L14 | Engineered bin definitions differ between the legacy Gold DAG and churn_v2 (unused by models) | Future skew risk | Unify definitions before use |
| L16 | Serving has no authentication, no request-body size limit, echoes some exception text, and loads pickled bundles without an integrity check | Not safe to expose publicly as-is | Auth, proxy body limits, generic errors, bundle checksum |
| L17 | One validation split is used for early stopping, model selection, calibration choice and threshold choice | Validation metrics are optimistic; test metrics are unaffected | Inner early-stopping split / nested CV |
| L15 | V2 implementation was AI-assisted under the owner's direction | Results are project-level, not individual authorship claims | See `CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md` |
