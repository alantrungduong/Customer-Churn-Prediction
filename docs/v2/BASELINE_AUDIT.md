# Baseline Audit (V1) — re-verified at the start of V2

- **Baseline:** commit `fa4de5be710213d48a443a52b975465d122d32a9` on `main`, tagged locally as `v1-baseline-audit`.
- **Source audit:** `AUDIT_CV_MISA_CustomerChurn.md`, kept outside the repository (it contains personal CV content).
- Every finding below was re-checked against the source at the baseline commit on 2026-12-10.

| # | V1 finding | Evidence (baseline) | Re-verified | V2 remediation |
|---|---|---|---|---|
| B1 | Test split used as `eval_set` for early stopping | `model_pipeline/src/model/xgboost_trainer.py:174-190` | yes | `churn_v2.models.training.fit_final` early-stops on validation only (unit test `test_early_stopping_uses_validation_not_test`). Legacy trainer fixed to a 3-way split (see `SERVING_VALIDATION_AND_SECURITY_REPORT.md`) |
| B2 | Train/eval overlap: `test.parquet` is a random subset of the full training file | `train.sh:33`, `eval.sh:135`, `tmp_proc.ipynb` | yes | Manifest-verified disjoint splits plus `TestSetGuard` |
| B3 | DAG evaluates on `TRAINING_DATA` | `churn_retraining_dag.py:157` | yes | Legacy DAG evaluates on a separate validation file. V2 evaluates on validation and test splits |
| B4 | Champion chosen by `training_f1_score` | `churn_retraining_dag.py:105,116` | yes | Validation ROC-AUC with paired bootstrap (`stage_select`). Legacy DAG ranks by a validation metric |
| B5 | Threshold gate does not block (`sys.exit(1)` commented out) | `eval.py:234` | yes | `governance.promotion.evaluate_gate` (blocking) plus registry approval. Legacy `eval.py` exits non-zero |
| B6 | Champion alias set unconditionally | `churn_retraining_dag.py:165-187` | yes | Challenger alias plus manual approval. `LocalModelRegistry.promote` requires an approved state |
| B7 | `LabelEncoder` fitted on all data before split; alphabetical codes for nominal features in LR; no scaling | `train.py:95-103` | yes | Fold-safe `ColumnTransformer` (one-hot, scaling) |
| B8 | "probability" = `max(p, 1-p)` | `xgboost_trainer.py:64` | yes | `ModelBundle.predict_frame` returns `probability_churn` and a separate `confidence` (tested) |
| B9 | No calibration, no threshold selection | — | yes | Platt/isotonic on the calibration split; cost/F1/Youden thresholds on validation |
| B10 | No CV, no HPO, no feature selection | — | yes | 5-fold CV, Optuna, 6 selectors inside the pipeline |
| B11 | SHAP configured but never enabled | `evaluator.py:41-49` | yes | SHAP executed with artifacts (`EXPLAINABLE_AI_REPORT.md`) |
| B12 | No PSI/CSI; drift endpoint on-demand with broken wiring (path, feature names, no timestamp) | `pre_processing.py:141`, `monitor.py:37-66` | yes | `monitoring.psi`, `monitoring.drift`. Serving wiring fixed (see serving report) |
| B13 | Drift endpoint accepts arbitrary file paths | `monitor.py:23-24` | yes | Removed / contained (serving report) |
| B14 | Batch returns `churn=0` silently on error | `predict.py:245-255` | yes | Record-level errors (serving report) |
| B15 | API `Total_Spend ≤ 1000` vs simulator up to 1200 | `schemas.py:16`, `simulate.py:29` | yes | Domains aligned (serving report) |
| B16 | `register_model.py` uses `runs:/{id}/model` | `register_model.py:68` | yes | Uses the configured artifact name |
| B17 | Integration tests import a non-existent `XGBoostTrainer`; integration CI fails | `tests/integration/*.py` | yes | Rewritten (see `TEST_AND_VALIDATION_REPORT.md`) |
| B18 | Report metrics (F1 = 1.0, test accuracy ~0.97) unverified and contradicted by artifacts | `report/report.txt:985-1059` | yes | V2 reports only metrics produced by committed code, with result files |
| B19 | Simulator export overwrites the training parquet | `lakehouse_etl_dag.py:252-275` | yes | V2 datasets live in separate, checksum-verified files and are never overwritten by the simulator |
| B20 | Docker images pushed to GHCR on every push to `main` | `.github/workflows/docker-build.yml` | yes | Push only on manual dispatch or `v*` tags (serving report) |

**New finding during V2 Phase 0:** the Kaggle training file is labelled by deterministic rules, and the testing file follows different rules (`DATASET_CARD.md`). This changes how every Kaggle metric must be interpreted (TDL-003).
