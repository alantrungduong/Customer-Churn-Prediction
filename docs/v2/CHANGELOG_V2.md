# Changelog — V2 (branch `feature/advanced-data-science-v2`, base `fa4de5b`)

## Added
- `churn_v2/` package:
  - data sources with SHA-256 verification; schema validation; deterministic stratified splits with content-hash manifests; `TestSetGuard`
  - row-wise `FeatureEngineer`; fold-safe `ColumnTransformer`; 6 feature selectors with stability measurement
  - model factory for 7 models; resampling inside pipelines; CV; Optuna HPO; validation early stopping
  - metrics: AUC, Gini, KS, PR-AUC, MCC, Brier, log loss, ECE, calibration slope/intercept, deciles/lift; bootstrap and paired-bootstrap CIs
  - Platt / isotonic calibration; cost / F1 / Youden thresholds; segment and fairness metrics
  - PSI/CSI with fixed bins; drift report; stress scenarios
  - `ModelBundle` with explicit probability semantics
  - blocking promotion gate, approval states, audit trail, rollback, MLflow lineage adapter
  - EDA / statistics module and executed notebooks; DuckDB SQL analytics (Trino-compatible); PySpark Bronze→Gold pipeline with parity checks
  - experiment campaign (`experiments.py`, `post_model.py`)
  - 49 unit + 4 integration tests
- `docs/v2/`: protocol, dataset card, data dictionary, reports for every phase, model card, risk register, approval policy, limitations, CV evidence, interview guide, audit.
- `serving_pipeline/`: `service_config.py`, `benchmark_serving.py`, `tests/` (29 tests).
- `model_pipeline/src/tests/unit/test_register_model.py`, `test_retraining_dag.py`.

## Fixed (audit findings B1–B20, see `BASELINE_AUDIT.md`)
- Early stopping on the test split; train/eval overlap; champion chosen by training F1; non-blocking gate; unconditional champion alias.
- `max(p, 1−p)` probability; silent `churn = 0` batch fallback; arbitrary file read in the drift endpoint.
- Monitoring path, feature-name and timestamp wiring; simulator/API domain mismatch.
- Wrong registry artifact URI; broken integration tests; evaluator passing when no threshold matched (now fails closed).

## Changed
- Serving responses: `probability_churn`, `predicted_class`, `confidence`, `threshold`, `model_source`, `model_version`. Batch returns record-level results plus a summary. `/health/ready` added.
- Retraining DAG: validation-metric ranking, disjoint hold-out task, challenger-only registration, manual approval and promotion.
- CI: churn_v2 / serving / model tests; Docker images pushed only on manual dispatch or `v*` tags; Dependabot monthly, grouped, max 5 PRs.

## Not changed
- Git history, upstream licence (Apache-2.0), infrastructure manifests (except the serving build context), V1 report.

## Release hardening (2026-12-10)
- Governance policy v2 (Gates A–F), scope-specific deployment eligibility, champion revocation with preserved history, and 8 regression tests.
- Metric re-verification: Bayes reference reframed as a finite-sample reference; ECE noise floor; MAE CI; bootstrap stability.
- Profile A quick start tested in a clean environment; README execution profiles A / B / C.
- Image publishing via `workflow_dispatch` requires `publish=true`.
- PR #16 opened on the owner's repository after a tree-preserving merge with its unrelated `main` history.
