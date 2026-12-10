# Test and Validation Report

**Executed:** 2026-12-10 on Windows 11, Python 3.11.6 (project venv), Java 17 (for PySpark).

## 1. Results

| Suite | Command | Passed | Failed | Skipped | Time |
|---|---|---|---|---|---|
| churn_v2 unit + integration | `cd churn_v2 && pytest tests` | **45** (41 unit + 4 integration) | 0 | 0 | 39.6 s |
| serving_pipeline | `pytest serving_pipeline/tests` | **29** | 0 | 0 | 1.8 s |
| model_pipeline unit + integration | `cd model_pipeline && PYTHONPATH=. pytest src/tests` | **30** | 0 | 0 | 13.1 s |
| **Total** | | **104** | **0** | **0** | |

Before V2, the model_pipeline integration suite stopped at collection with 2 errors (it imported a non-existent `XGBoostTrainer`), and the GitHub integration workflow failed. V1 had 6 unit tests in total, covering only the MLflow tracker wrapper.

## 2. Coverage by requirement

| Area | Tests (file::test) |
|---|---|
| Data validation | `test_data.py::test_validation_flags_schema_and_domain_errors` |
| Splitting / leakage | `test_split_is_disjoint_stratified_and_complete`, `test_split_is_deterministic`, `test_overlap_assertion_detects_leakage`, `test_duplicate_ids_rejected`, `test_manifest_roundtrip_detects_tampering` |
| Test set not used for HPO / feature selection / threshold / calibration | `test_locked_test_guard_blocks_non_final_use` (guard), plus a structural guarantee: `optimise`, the selectors, `select_threshold` and the calibrator never receive test data (`experiments.py`); `test_access_log.jsonl` shows one access per track |
| Preprocessing fitted on allowed data only | `test_features_and_leakage.py::test_scaler_statistics_come_from_training_rows_only`, `test_selector_and_sampler_fit_on_training_fold_only`, `test_early_stopping_uses_validation_not_test` |
| Feature engineering | `test_feature_engineer_is_rowwise`, `test_onehot_handles_unknown_categories_and_no_label_encoding` |
| Feature selection | `test_correlation_filter_drops_redundant_feature`, `test_selection_stability` |
| Metrics | `test_metrics_calibration.py::test_gini_and_ks_definitions`, `test_threshold_metrics_confusion_counts`, `test_decile_table_gains_monotone`, `test_bootstrap_ci_contains_estimate_and_paired_diff_sign` |
| Calibration | `test_calibrated_scores_have_low_ece_and_unit_slope`, `test_calibrator_repairs_distorted_probabilities[sigmoid/isotonic]` |
| Threshold selection | `test_threshold_selection_objectives` (cost-optimal threshold ≈ 1/(1+9) for costs 1:9) |
| Statistics helpers (added after audit F-07) | `test_statistics.py` (Holm/BH vs statsmodels, Wilson vs statsmodels, PSI closed form, low-cardinality numeric PSI regression) |
| PSI / CSI | `test_psi_*` (5 tests incl. missing, out-of-range, unseen levels, fixed bins, saturated scores) |
| Drift | `test_drift_report_status_and_no_concept_drift_claim` |
| Promotion gate / registry / rollback | `test_gate_blocks_on_any_failed_check`, `test_registry_requires_approval_and_supports_rollback`; model_pipeline `test_register_model.py`; `test_retraining_dag.py` |
| Probability semantics, serialization, offline = online | `test_bundle_probability_semantics`, `test_bundle_serialization_roundtrip`, `test_bundle_rejects_bad_input_loudly`; serving `test_api.py` consistency test |
| API validation / security | serving `test_api.py` (record-level batch errors, unknown categories 422, path traversal rejected, readiness 503/200, production-log schema + timestamp) |
| End-to-end | `tests/integration/test_end_to_end.py::test_full_lifecycle` (generate → split → HPO → fit → calibrate → threshold → bundle → reload → locked test → drift → gate → registry) |
| SQL / Spark parity | `tests/integration/test_sql_spark_parity.py` (3 tests, including a real PySpark local session) |
| Legacy training pipeline | `model_pipeline/src/tests/integration/*` (3-way split, validation early stopping, wrapper semantics, offline MLflow round trip) |

## 3. Not executed / blocked

| Item | Status | Reason |
|---|---|---|
| Docker image builds, docker-compose stacks | Not executed | Docker daemon unavailable |
| Airflow DAG runs | Not executed (DAG tested with Airflow stubbed) | No Airflow runtime |
| Feast / Redis online parity | Not executed | Feast not installed; Redis needs Docker |
| Trino query execution | Not executed (DuckDB used) | Docker unavailable |
| GitHub Actions | Not executed | No push before approval |
| Evidently HTML drift report | Not executed (returns 501 when Evidently is not installed) | Optional dependency |

## 4. Experimental validation

All experiment results in `docs/v2/results/` were produced by the committed code in this environment. See `FINAL_EXPERIMENTAL_REPORT.md`.
