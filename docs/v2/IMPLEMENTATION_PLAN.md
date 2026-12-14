# Implementation Plan — Customer Churn Prediction V2

## Phase 0 findings that shaped the plan

| Item | Finding |
|---|---|
| Repository | `D:/…/CNM_CHURN_RETURN`, baseline `fa4de5b` (`main`, clean), local tag `v1-baseline-audit`; work branch `feature/advanced-data-science-v2` |
| Remotes | `origin` = team repo, `alan` = owner's repo. **Nothing is pushed until the owner approves** |
| Environment | Windows 11, Ryzen 5 5500U (6C/12T), 23.3 GB RAM, GTX 1650 4 GB (unused), ~6 GB free on D:. Python 3.11 venv via `uv` (`.venv/`, git-ignored). Java 17 is available, so PySpark local mode is possible. **The Docker daemon is not running**, so no container stack (Kafka, Airflow, Trino, MLflow server) can be executed here |
| OS policy | Windows Application Control blocks some unsigned native DLLs (xgboost 3.x, duckdb ≥ 1.2). Compatible versions are pinned (TDL-007) |
| Data access | The DVC remote is a private S3 bucket and is not accessible. The original public Kaggle dataset was downloaded and verified with SHA-256 |
| Licences | Code: Apache-2.0 (upstream, preserved). Kaggle data licence not verified, so the data is not committed |
| GitHub Actions on push | `ci.yml`, `model-tests.yml`, `security-scan.yml`, `docker-build.yml` (the latter pushed images to GHCR; changed to manual/tag only), Dependabot |
| Key data finding | The Kaggle training file is labelled by deterministic rules, and the testing file follows different rules. This led to the two-track design (TDL-003) |

## Work breakdown (dependency order)

1. **Data layer:** sources with checksums, validation, deterministic splits with manifests, test-set guard.
2. **EDA and statistics:** reusable module, notebooks, reports (training data only).
3. **Leakage-safe modelling core:** fold-safe pipelines, CV, HPO, early stopping on validation.
4. **Feature engineering and selection:** ablation and 6 selectors inside CV, with stability measurement.
5. **Imbalance and threshold:** strategies inside training folds, a controlled prevalence experiment, cost-based threshold.
6. **Model comparison:** 7 models (including Dummy), Optuna with fixed budgets, paired bootstrap selection.
7. **Evaluation and calibration:** full metric set, bootstrap CIs, deciles, Platt/isotonic on the calibration split.
8. **XAI, fairness, stability, stress, simulation-based backtest.**
9. **SQL (DuckDB, Trino-compatible) and PySpark,** with parity checks.
10. **Governance:** blocking promotion gate, approval states, audit trail, rollback, lineage.
11. **Legacy fixes:** serving semantics and security, DAG selection and gating, trainer leakage, broken tests, CI publishing.
12. **Documentation, CV evidence, independent audit, release checklist.**

## Compute budget (fixed before running)

- Kaggle track CV/HPO on a 60k stratified subsample of the training split. Optuna: 10 trials / 240 s per model.
- Simulated track: full 60k training split. Optuna: 25 trials / 420 s per model.
- Heavy jobs run sequentially (one at a time, 6 threads) to avoid CPU contention.

## Out of scope (with reasons)

- Running the Docker/Kubernetes stack: the Docker daemon is unavailable. Configuration is updated, but runtime behaviour there is **not verified**.
- Credit-scoring artefacts (scorecard, WoE/IV, PD, reject inference) **on churn data**: there is no business basis. A separate credit-risk extension is proposed in `MISA_JD_FINAL_GAP_ANALYSIS.md`.
