# MISA Data Scientist JD — Final Gap Analysis

**Scope.** This document maps the skill list of the target MISA Data Scientist job description to evidence in this repository (branch `feature/advanced-data-science-v2`). The skill list was supplied by the repository owner. The JD text itself is not stored in the repository, so requirements that are not in the list (years of experience, degree, domain experience) are discussed only in general terms in §3.

**Rules applied.**
- Evidence means code plus a result file plus tests, not a document that describes an intention.
- All numbers come from `docs/v2/results/**` or existing `docs/v2/*.md` reports. The full claim-by-claim evidence is in `VERIFIED_CV_CLAIMS.md`.
- The project is **customer churn classification on synthetic data**. It is not credit scoring. Where a skill is relevant to credit risk, the honest status is "transferable", not "done".
- Attribution: V1 is a team project; all V2 work was produced with an AI coding assistant under the owner's direction (`CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md`). "Verified" below means *the repository verifies the technique works*. It does not mean the owner has personally mastered it. That is tracked in the owner checklist in the contribution log.

**Status legend**

| Status | Meaning |
|---|---|
| FULLY_VERIFIED | Implemented, executed, results on file, covered by tests or reproducible pipeline output |
| PARTIALLY_VERIFIED | Executed, but in a reduced form (local engine, simulated data, local store) |
| TRANSFERABLE_EXPERIENCE | Closely related work exists; the exact JD item was not done |
| IMPLEMENTED_NOT_EXECUTED | Code or configuration exists but was not run in V2 |
| NOT_IMPLEMENTED | No implementation |
| NOT_APPLICABLE | The item does not make sense for this dataset / problem |
| BLOCKED | Could not be done in this environment |

---

## 1. MUST-HAVE skills

| Skill | Status | Evidence path | Honest note |
|---|---|---|---|
| Python | FULLY_VERIFIED | `churn_v2/src/churn_v2/` (package); `churn_v2/tests/` (37 unit + 4 integration tests pass) | Python 3.11 package with typed modules. V2 code is AI-assisted |
| pandas | FULLY_VERIFIED | `churn_v2/src/churn_v2/analysis/statistics.py`, `data/validation.py`, `features/engineering.py` | Used for validation, EDA and feature engineering on 440,832 + 64,374 + 250,000 rows |
| scikit-learn | FULLY_VERIFIED | `models/registry.py::build_pipeline`, `features/preprocessing.py::build_preprocessor`, `features/selection.py` | Fold-safe `Pipeline` / `ColumnTransformer`, custom `CorrelationFilter`, `RFECV`, `SelectFromModel`, calibration |
| XGBoost | FULLY_VERIFIED | `models/registry.py::make_estimator`, `models/training.py::fit_final`; `docs/v2/results/kaggle/stage_hpo.csv` | Tuned with Optuna, early stopping on validation. It is the Kaggle-track final model, but its in-distribution AUC ≈ 1.0 is a label artefact — cite the external AUC 0.6582 instead |
| SQL | PARTIALLY_VERIFIED | `churn_v2/sql/queries.sql`; `analysis/sql_analytics.py`; `docs/v2/results/sql/` | CTEs, `ROW_NUMBER`, `NTILE`, `PERCENT_RANK`, `LAG`, rolling `AVG() OVER`. Executed on **DuckDB 1.1.3**; written to be Trino-compatible but **not executed on Trino** (TDL-008). Parity with pandas: max abs diff 0.0 |
| PySpark | PARTIALLY_VERIFIED | `churn_v2/spark/spark_pipeline.py`; `docs/v2/results/spark_pipeline_results.json` | Bronze/Silver/Gold with explicit schema, quarantine and window functions. **Local mode** (`local[4]`), no cluster. Parity with pandas 8.9e-16. Spark took 27.95 s vs 1.00 s for pandas at 440k rows |
| EDA | FULLY_VERIFIED | `analysis/statistics.py`; `pipelines/run_eda.py`; `docs/v2/EDA_REPORT.md`; `docs/v2/results/eda/` | Found that the Kaggle training file is rule-labelled (51.1% of rows covered by 4 rules with 100% churn) |
| Feature Engineering | FULLY_VERIFIED | `features/engineering.py::FeatureEngineer`; `docs/v2/FEATURE_ENGINEERING_REPORT.md` | 9 engineered features, ablation with a pre-registered rule. Kaggle LR gained +0.0135 CV AUC, but features were **not adopted** under the rule (TDL-011). No temporal/aggregate features (snapshot data) |
| Feature Selection | FULLY_VERIFIED | `features/selection.py`; `docs/v2/results/simulated/stage_features.csv` | 6 selectors inside CV with Jaccard stability. L1 recovered exactly the 5 true signal features (Jaccard 1.00, CV AUC 0.6687) |
| Logistic Regression | FULLY_VERIFIED | `docs/v2/results/simulated/final_results.json`; `simulated/explain_lr_coefficients.csv` | Selected simulated-track model: test AUC 0.6668 vs Bayes 0.6674. Coefficients reported as odds ratios per SD |
| Random Forest | FULLY_VERIFIED | `docs/v2/results/MODEL_COMPARISON.csv`; `*/stage_hpo.csv` | Compared and tuned; not selected (simulated: significantly worse than the leader by paired bootstrap) |
| Gradient Boosting | FULLY_VERIFIED | XGBoost, LightGBM, CatBoost in `models/registry.py`; `*/stage_hpo.csv`; `*/stage_select_paired_bootstrap.csv` | On simulated data, CatBoost / XGBoost / LightGBM were statistically tied with LR; LR was chosen by the tie-break rule (log loss, fit time) |
| Probability and Statistics | FULLY_VERIFIED | `analysis/statistics.py` (Mann–Whitney, Welch t, χ², Cramér's V, Holm, BH, Wilson CI); `evaluation/bootstrap.py`; `docs/v2/STATISTICAL_ANALYSIS_REPORT.md` | 10/10 correct signal/noise decisions vs ground truth; paired bootstrap for model comparison. A portfolio does not replace formal statistics training |
| AUC / Gini | FULLY_VERIFIED | `evaluation/metrics.py::gini`; `*/final_results.json` | Simulated test AUC 0.6668, Gini 0.3336; Kaggle external AUC 0.6582, Gini 0.3164. Test `test_gini_and_ks_definitions` |
| KS | FULLY_VERIFIED | `evaluation/metrics.py::ks_discrimination`; `monitoring/drift.py::ks_test` | Both meanings are implemented and kept apart: KS discrimination (simulated test 0.2449) vs KS two-sample drift test (external score KS 0.402) |
| Precision | FULLY_VERIFIED | `evaluation/metrics.py::threshold_metrics`; `*/final_results.json` | Reported at the operating threshold and at 0.5 |
| Recall | FULLY_VERIFIED | Same | At the cost-optimal threshold 0.21 recall is 0.999 because 99.5% of test customers are flagged — this is an artefact of the cost assumption (see interview guide) |
| Model Calibration | FULLY_VERIFIED | `evaluation/calibration.py`; `evaluation/metrics.py::expected_calibration_error`; `*/stage_calibration.csv` | Measured against true probabilities: ECE 0.0093, MAE vs truth 0.0132. Calibration fails under shift (external ECE 0.4952) — documented, not hidden |
| PSI | FULLY_VERIFIED | `monitoring/psi.py`; `*/stability_summary.json`; `simulated/monitoring_stream_daily.csv` | Score PSI 1.2107 on the external file; first alert on simulated day 6 of a drifting stream. Offline / simulated, not a live production monitor |
| Data Leakage Prevention | FULLY_VERIFIED | `data/splits.py::TestSetGuard`, `assert_disjoint`; `tests/unit/test_features_and_leakage.py`; `docs/v2/BASELINE_AUDIT.md` | Fold-safe preprocessing, guarded one-time test access, hash manifests. Fixed V1 leakage (early stopping on test, encoder fitted before split) |
| Out-of-time Validation | PARTIALLY_VERIFIED | `pipelines/post_model.py::stage_temporal`; `docs/v2/results/simulated/temporal_validation.json`, `temporal_backtest.csv` | **Simulation-based only**: frozen / rolling / expanding windows on a simulated stream (status `SIMULATION_BASED`). The Kaggle files have no timestamps (`kaggle/temporal_validation.json`: `NOT_APPLICABLE`). No OOT on real data |
| Explainable AI | FULLY_VERIFIED | `pipelines/post_model.py::stage_explain`; `*/explain_*.csv`, `*/explain_summary.json`; `docs/v2/figures/shap_*.png`, `pdp_ice_*.png` | SHAP (Linear/Tree), permutation importance, PDP/ICE, odds ratios. Associational, not causal |
| Practical model deployment | PARTIALLY_VERIFIED | `churn_v2/src/churn_v2/serving/bundle.py`; `serving_pipeline/` (29 tests); `docs/v2/results/serving_benchmark_*.json` | Serialized bundle + hardened FastAPI service, tested and benchmarked **in-process** (p50 23.4 ms simulated bundle). Docker images and the compose / K8s stack were **not executed**. No production users or traffic |

## 2. NICE-TO-HAVE skills

| Skill | Status | Evidence path | Honest note |
|---|---|---|---|
| MLflow | PARTIALLY_VERIFIED | `governance/mlflow_adapter.py`; `docs/v2/results/*/governance_run.json` | Tracking + registry exercised with a **local file store** (`tracking_uri: "local file store: churn_v2/mlruns"`). No MLflow server |
| Feature Store | IMPLEMENTED_NOT_EXECUTED | `data-pipeline/churn_feature_store/churn_features/feature_repo/` (Feast, team V1 code); `docs/v2/FEATURE_STORE_VALIDATION_REPORT.md` | Feast definitions were written by the V1 team. V2 did only a **static review** (Feast not installed; Redis needs the unavailable Docker stack); the serving tests monkeypatch the online lookup. The review found the 10 model feature names match, but the binned-feature definitions differ between the Gold DAG and churn_v2 (unused by any model). Point-in-time correctness: not verified / not applicable. Training–serving consistency is guaranteed by the serialized `ModelBundle` instead |
| Model Monitoring | PARTIALLY_VERIFIED | `monitoring/psi.py`, `monitoring/drift.py`; `simulated/monitoring_stream_daily.csv`; hardened serving drift endpoint (`SERVING_VALIDATION_AND_SECURITY_REPORT.md`) | PSI/CSI, KS/χ² with Bonferroni, score PSI, performance when labels exist. Offline / simulated; Prometheus/Grafana stack not run |
| Model Governance | PARTIALLY_VERIFIED | `governance/promotion.py`; `docs/v2/MODEL_APPROVAL_POLICY.md`; `*/governance_run.json` | Blocking gate, approval states, audit trail, rollback; unit-tested. Weakness: the gate uses validation metrics, so all 6 Kaggle candidates passed although they fail on external data. No real reviewer |
| Model Risk Management | TRANSFERABLE_EXPERIENCE | `docs/v2/MODEL_RISK_REGISTER.md`, `MODEL_LIMITATIONS.md`, `TECHNICAL_DECISION_LOG.md` | Risk register, limitations and decision log exist as documents. There is no independent validation function or regulatory framework. Writing a register ≠ operating MRM |
| Backtesting | PARTIALLY_VERIFIED | `simulated/temporal_backtest.csv`, `simulated/temporal_validation.json` | Simulation-based: last-5-day mean ECE frozen 0.0632 vs rolling 0.0242 vs expanding 0.0347, with near-identical AUC (0.6892–0.6894). Not a regulatory PD backtest |
| Stress Testing | PARTIALLY_VERIFIED | `monitoring/stress.py`; `*/stress_tests.csv` | Input stress tests (missing values, feature shifts, outliers, unknown categories, prevalence shift). E.g. simulated prevalence 0.2: AUC 0.676 but ECE 0.329. These are **model-input** stress tests, not macroeconomic scenario stress tests used in credit risk |
| Credit Scoring | NOT_IMPLEMENTED | — | Out of scope on churn data (`IMPLEMENTATION_PLAN.md`). See the extension proposal in §5 |
| Scorecard | NOT_IMPLEMENTED | — | No points-based scorecard. LR with odds ratios is the nearest building block |
| WoE / IV | NOT_IMPLEMENTED | — | Binning is fixed-edge for features only; no WoE transform or IV ranking |
| Probability of Default | NOT_APPLICABLE | — | There is no default event. Calibration of churn probabilities (C10) is transferable to PD calibration, but it is not a PD model |
| Reject Inference | NOT_APPLICABLE | — | Churn data has no accept/reject decision, so there is no rejected population |
| Anomaly Detection | NOT_IMPLEMENTED | `data/validation.py`; `DATA_QUALITY_REPORT.md` (IQR and robust-z checks found 0 outliers) | Only rule-based outlier checks for data quality. No anomaly-detection model |
| Semi-supervised Learning | NOT_IMPLEMENTED | — | All data is labelled |
| Graph Features | NOT_IMPLEMENTED | — | No relational data (one row per customer, no links) |

### Summary counts

| Group | FULLY_VERIFIED | PARTIALLY_VERIFIED | TRANSFERABLE | IMPLEMENTED_NOT_EXECUTED | NOT_IMPLEMENTED | NOT_APPLICABLE |
|---|---|---|---|---|---|---|
| Must-have (23) | 19 | 4 (SQL, PySpark, OOT, deployment) | 0 | 0 | 0 | 0 |
| Nice-to-have (15) | 0 | 5 | 1 | 1 | 6 | 2 |

The weakest areas for a credit-focused DS role are exactly the credit-specific nice-to-haves (scorecard, WoE/IV, PD, reject inference) and real-data out-of-time validation.

---

## 3. What a portfolio cannot provide

The repository can show **methods**. It cannot show:

| Requirement type | Why the portfolio cannot satisfy it | What to do |
|---|---|---|
| Years of professional experience | Commit history of a student/team project is not employment | State actual experience honestly; present this as a project |
| Degree / major requirements | Not a repository matter | State the actual degree and expected graduation date |
| Banking / fintech / credit domain experience | No real credit data, no regulator, no business stakeholders | Use §5 to build a credit-specific project; read regulatory basics (see §4) |
| Real production ownership (on-call, SLAs, real users) | Nothing was deployed to users; the container stack was not executed | Do not claim it. Describe what was tested in-process |
| Working with real, messy customer data | Both tracks are synthetic and technically clean (0 missing, 0 duplicates) | Mention the limitation proactively |
| Individual authorship | V1 is team code; V2 is AI-assisted | Complete the checklist in `CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md` §3 before interviews |

---

## 4. Prioritized learning list

Ordered by expected value for a credit-oriented Data Scientist interview.

1. **Personally reproduce and explain the V2 core** (splits + `TestSetGuard`, calibration, PSI, gate). Without this, every CV line is at risk. Use `TECHNICAL_INTERVIEW_GUIDE.md`.
2. **WoE / IV and scorecard construction**: monotonic binning, WoE transform, IV thresholds, LR on WoE, points-to-double-odds (PDO) scaling.
3. **PD modelling and calibration to a central tendency**: calibration-in-the-large, rating-grade mapping, binomial / Jeffreys tests per grade, Hosmer–Lemeshow and its weaknesses.
4. **Out-of-time validation on real dated data**: vintage analysis, observation/performance windows, roll rates, target definition (e.g. 90+ DPD).
5. **Credit-specific monitoring**: PSI/CSI per feature, Gini drift, characteristic analysis; when to recalibrate vs redevelop.
6. **Reject inference**: augmentation / reweighting, parcelling, fuzzy augmentation; why it is fundamentally unverifiable without experiments.
7. **Model risk management basics**: independent validation, model inventory, documentation standards (e.g. SR 11-7 concepts), challenger models.
8. **SQL depth on a real engine** (Trino/Postgres): query plans, partitioning, incremental loads.
9. **Spark on a real cluster or Databricks Community**: partitioning, skew, broadcast joins.
10. **Nice-to-haves**: anomaly detection (Isolation Forest), semi-supervised (self-training / label propagation), graph features (degree, shared-device links for fraud).

---

## 5. Proposed separate credit-risk extension project (proposal only — nothing below is implemented)

**Goal.** Produce real evidence for the credit-specific JD items, in a **separate repository**, so that churn results are never relabelled as credit results.

| Element | Proposal |
|---|---|
| Data | A public consumer-credit dataset **with real application / issue dates** and, ideally, a rejected-applications file (for example Lending Club loan data). Licence, availability and redistribution terms must be checked before use, and the data should not be committed |
| Target definition | Documented default definition (e.g. charged-off / 90+ DPD within a fixed performance window); exclude loans whose performance window is incomplete |
| Splits | Train on early vintages, validate on later vintages, and keep the latest vintages as a locked **out-of-time** test. Report in-time vs out-of-time Gini/KS |
| Baseline model | Classic scorecard: monotonic binning → WoE → IV-based screening → logistic regression → points scaling (PDO) |
| Challenger | Gradient boosting (LightGBM/XGBoost) with monotonic constraints, plus SHAP. Compare Gini/KS, calibration and stability with the scorecard |
| PD calibration | Calibrate to the observed default rate; grade-level binomial tests; reliability curves; Brier / ECE |
| Stability | PSI of the score and CSI per characteristic across vintages; re-use `churn_v2.monitoring.psi` |
| Reject inference | **Discussion and sensitivity analysis only**: known-good/bad vs augmentation/parcelling, and why results cannot be validated without randomized approvals |
| Governance | Model card, limitations, risk register, approval gate re-used from `churn_v2.governance` |
| Honesty constraints | Same rules as V2: one-time test access, result files for every number, AI-assistance disclosure |

Success criteria for the extension: an OOT Gini with bootstrap CI, a calibrated PD with grade-level tests, PSI across at least three vintages, and a scorecard-vs-GBDT comparison with an explicit interpretability trade-off.
