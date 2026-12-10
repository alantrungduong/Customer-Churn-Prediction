# Requirements Traceability Matrix

**Status values:** NOT_STARTED · IN_PROGRESS · IMPLEMENTED · TESTED · EXPERIMENTALLY_VERIFIED · BLOCKED · NOT_APPLICABLE_WITH_JUSTIFICATION

## A. Implementation prompt requirements

| ID | Requirement | Existing (V1) | Implementation (V2) | Acceptance criteria | Evidence | Status |
|---|---|---|---|---|---|---|
| P0 | Baseline preservation, branch, planning docs | — | tag `v1-baseline-audit`, branch, plan / audit / decision log | history intact, no push | `git log`, `IMPLEMENTATION_PLAN.md`, `BASELINE_AUDIT.md`, `TECHNICAL_DECISION_LOG.md` | IMPLEMENTED |
| P1.1 | Problem formulation (snapshot vs future) | none | model card, dataset card, limitations | explicit "not future prediction" | `MODEL_CARD.md`, `MODEL_LIMITATIONS.md` | IMPLEMENTED |
| P1.2 | Dataset audit | partial EDA | provenance (SHA-256, MD5 link), rule-label finding, shift analysis | documented, reproducible | `DATASET_CARD.md`, `results/eda/*rule_purity*` | EXPERIMENTALLY_VERIFIED |
| P1.3 | Dataset reproducibility (versioning, checksums, manifests, lineage) | DVC pointers (remote inaccessible) | `prepare_data`, manifests, `TestSetGuard` | tamper detection tested | `results/dataset_manifest.json`, `test_data.py` | TESTED |
| P2 | Advanced EDA + statistics (tests, effect sizes, multiple-testing correction) | basic plots | `analysis/statistics.py`, executed notebooks, reports | correct on known truth | `STATISTICAL_ANALYSIS_REPORT.md` (10/10 decisions) | EXPERIMENTALLY_VERIFIED |
| P3 | Leakage-safe experimental design | test used for early stopping, overlap, training-F1 champion | 4-way split, fold-safe pipelines, guard, validation early stopping | leakage tests pass; 1 test access per track | `EXPERIMENTAL_PROTOCOL.md`, `test_features_and_leakage.py`, `test_access_log.jsonl` | TESTED |
| P4 | Feature engineering + ablation | notebook-only, unused | `FeatureEngineer`, one-hot / ordinal, scaling, ablation | decided by validation rule | `FEATURE_ENGINEERING_REPORT.md` | EXPERIMENTALLY_VERIFIED |
| P5 | Feature selection (filter / wrapper / embedded, stability) | none | 6 selectors inside CV + Jaccard | compared on CV, size, stability | `FEATURE_SELECTION_REPORT.md` | EXPERIMENTALLY_VERIFIED |
| P6 | Imbalance + threshold optimization | `class_weight` only, fixed 0.5 | 5 strategies, controlled prevalence, cost / F1 / Youden thresholds | resampling in folds only; threshold on validation | `CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md` | EXPERIMENTALLY_VERIFIED |
| P7 | 6 models + Dummy, CV, Optuna HPO, selection metric | 6 models, fixed params | factory, CV, Optuna with fixed budgets, paired bootstrap | rule pre-registered | `MODEL_TRAINING_REPORT.md`, `HYPERPARAMETER_OPTIMIZATION_REPORT.md`, `MODEL_COMPARISON_REPORT.md` | EXPERIMENTALLY_VERIFIED |
| P8 | Advanced evaluation (Gini, KS, MCC, Brier, lift, bootstrap CIs, segments, errors) | acc / F1 / AUC | `evaluation/metrics.py`, `bootstrap.py`, `segments.py` | metrics unit-tested | `MODEL_EVALUATION_REPORT.md`, `MODEL_COMPARISON.csv`, `SEGMENT_EVALUATION.csv` | EXPERIMENTALLY_VERIFIED |
| P9 | Probability semantics + calibration | `max(p, 1−p)` | `ModelBundle`, Platt / isotonic on calibration split, ECE / slope | serving uses selected calibrator; tests | `MODEL_CALIBRATION_REPORT.md`, bundle + API tests | EXPERIMENTALLY_VERIFIED |
| P10 | XAI (coefficients, permutation, SHAP global / local, PDP / ICE) | SHAP never enabled | `post_model.stage_explain` | artifacts generated | `EXPLAINABLE_AI_REPORT.md`, `figures/shap_*` | EXPERIMENTALLY_VERIFIED |
| P11 | Fairness / segment evaluation with uncertainty | none | Wilson CIs, DPD / EOD / EOdds, min-n | no compliance claim | `MODEL_FAIRNESS_REPORT.md` | EXPERIMENTALLY_VERIFIED |
| P12 | PSI / CSI, drift, stress, Evidently wiring fix | Evidently only, broken wiring | `monitoring/*`, serving wiring | PSI edge cases tested; alerts | `MODEL_STABILITY_REPORT.md`, `DRIFT_MONITORING_REPORT.md`, `STRESS_TEST_REPORT.md` | EXPERIMENTALLY_VERIFIED |
| P13 | Temporal validation / backtesting | random timestamps | simulation-based rolling / expanding backtest; Kaggle N/A | labelled simulation-based | `TEMPORAL_VALIDATION_AND_BACKTESTING_REPORT.md` | EXPERIMENTALLY_VERIFIED (simulation only); Kaggle NOT_APPLICABLE_WITH_JUSTIFICATION |
| P14a | SQL analytics (CTE, window functions, DQ, monitoring) | demo `COUNT(*)` | `sql/queries.sql` on DuckDB | parity with pandas | `SQL_ANALYTICS_REPORT.md` | EXPERIMENTALLY_VERIFIED on DuckDB; Trino BLOCKED (Docker) |
| P14b | PySpark pipeline + parity + honest benchmark | none | `spark/spark_pipeline.py` | parity ≤ 1e-12; benchmark | `PYSPARK_DATA_PROCESSING_REPORT.md` | EXPERIMENTALLY_VERIFIED (local mode) |
| P15 | Feature store / point-in-time | Feast code | static review | — | `FEATURE_STORE_VALIDATION_REPORT.md` | BLOCKED (Feast / Redis not runnable); PIT NOT_APPLICABLE (snapshot data) |
| P16 | Governance / MRM (lineage, gate, approval, audit, rollback, docs) | unconditional champion | `governance/*`, MLflow lineage tags | gate blocks; rollback tested | `MODEL_APPROVAL_POLICY.md`, `governance_run.json`, `MODEL_CARD.md`, `MODEL_RISK_REGISTER.md`, `MODEL_VALIDATION_REPORT.md` | TESTED + executed (local) |
| P17 | MLOps integration | — | bundle served via `CHURN_V2_BUNDLE_PATH`; DAG challenger flow | offline tests | `SYSTEM_ARCHITECTURE_V2.md` | TESTED (offline); runtime BLOCKED (Docker) |
| P18 | Serving reliability and security fixes | audit defects | record-level errors, readiness, path-safety, schema | 29 tests | `SERVING_VALIDATION_AND_SECURITY_REPORT.md`, `results/serving_benchmark_*.json` | TESTED |
| P19 | Automated tests + CI fixes | 6 unit, broken integration | 112 tests; CI workflows updated; publish gated | all pass locally | `TEST_AND_VALIDATION_REPORT.md` | TESTED (local); CI runs not executed |
| P20 | Final experimental campaign | — | 2 tracks × all stages | protocol adhered | `FINAL_EXPERIMENTAL_REPORT.md` | EXPERIMENTALLY_VERIFIED |
| P21 | README + figures | V1 README | V2 section + 24 figures | no unverified metrics | `README.md`, `docs/v2/figures/` | IMPLEMENTED |
| P22 | MISA JD gap analysis | — | — | — | `MISA_JD_FINAL_GAP_ANALYSIS.md` | IMPLEMENTED |
| P23 | CV evidence + interview guide (≥ 60 Q) | — | — | verified numbers only | `VERIFIED_CV_CLAIMS.md`, `CV_*.md`, `CV_LATEX_READY.tex`, `TECHNICAL_INTERVIEW_GUIDE.md` | IMPLEMENTED |
| P24 | Independent audit + release readiness | — | separate reviewer context | CRITICAL / HIGH fixed | `FINAL_INDEPENDENT_AUDIT.md`, `RELEASE_READINESS_CHECKLIST.md` | see audit |

## B. MISA JD technical requirements → evidence

See `MISA_JD_FINAL_GAP_ANALYSIS.md` for the full classification. Short map:

| JD item | Evidence |
|---|---|
| Python / pandas / scikit-learn / XGBoost | `churn_v2/` |
| SQL | `sql/queries.sql` (DuckDB) |
| PySpark | `spark/` |
| EDA / statistics | P2 |
| Feature engineering / selection | P4, P5 |
| LR / RF / GBM | P7 |
| AUC / Gini / KS / precision / recall | P8 |
| Calibration | P9 |
| PSI | P12 |
| Leakage prevention | P3 |
| Out-of-time validation | P13 (simulation only) |
| XAI | P10 |
| Deployment | P18 |
| MLflow / Feature Store / Monitoring / Governance | P16, P15, P12 |
| Backtesting / stress testing | P13, P12 |
| Credit-specific items | not implemented (out of scope; separate extension proposed) |
