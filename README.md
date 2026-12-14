# Customer Churn Prediction — Leakage-Controlled Modelling, Calibration and Model Risk Controls

[![CI](https://github.com/alantrungduong/customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](churn_v2/pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

An end-to-end churn-modelling project in two parts. The original team-built **MLOps system** handles streaming ingestion, a lakehouse, a feature store, retraining and serving. **V2** adds a data-science layer (`churn_v2/`) focused on scientific validity:
- leakage-controlled experimental design;
- statistical EDA;
- feature selection;
- probability calibration;
- explainability;
- stability monitoring (PSI/CSI);
- stress testing;
- model governance with explicit deployment-eligibility gates.

> **Status.** This is a research / portfolio project, **not a production system**. Every number below comes from a committed result file in [`docs/v2/results/`](docs/v2/results/) and was produced by the code in this repository. Synthetic results are labelled as such. The containerized infrastructure was **not** executed for V2 (see [Limitations](#limitations)).

---

## Contents

1. [Objectives](#objectives)
2. [Key findings](#key-findings)
3. [Architecture](#architecture)
4. [Data](#data)
5. [Methodology](#methodology)
6. [Verified results](#verified-results)
7. [Model governance](#model-governance-and-model-risk-management)
8. [SQL, PySpark and MLOps](#sql-pyspark-and-mlops)
9. [Testing](#automated-testing)
10. [Reproduce](#reproduce)
11. [Limitations](#limitations)
12. [Future work](#future-work)
13. [Attribution, AI assistance and licence](#attribution-ai-assistance-and-licence)

---

## Objectives

- Estimate **calibrated** churn probabilities, P(churn = 1 | customer features), and derive cost-based retention targeting.
- Measure performance **honestly**: no leakage between fitting, selection, calibration and final testing.
- Make model risk visible: discrimination vs calibration, distribution shift, robustness, fairness diagnostics, and whether a model is *eligible to be deployed* for a given population.

The task is **binary classification on cross-sectional customer snapshots**. There is no prediction timestamp, so it is not future-churn forecasting.

## Key findings

1. **A public benchmark that looks solved is not.** The Kaggle training file is labelled by deterministic rules (e.g. Monthly contract, support calls > 5, age > 50 ⇒ 100% churn). Tree models therefore reach ROC-AUC ≈ 1.0 in distribution. On the Kaggle *testing* file, which follows different rules, the selected model drops to **AUC 0.658** with **ECE 0.495**.
2. **Monitoring catches the shift without labels.** Score PSI is **1.21** and feature CSI reaches 0.38 (support calls), which raises an alert with the recommendation "retrain a challenger, do not auto-promote".
3. **With known ground truth, the methodology recovers the truth.** On a simulator whose true churn probability is known:
   - the selected logistic regression is statistically indistinguishable from the finite-sample Bayes reference (test AUC **0.6668** vs **0.6674**);
   - its probabilities are within **0.013** of the truth on average;
   - L1 feature selection recovers exactly the **5/5** true signal features.
4. **Good validation performance ≠ deployable.** All six Kaggle candidates passed the original validation gate. Policy v2 therefore separates *selection* from *scope-specific deployment eligibility* (Gates A–F), and the external population is **BLOCKED**.

## Architecture

```mermaid
flowchart LR
  subgraph Data
    K[(Kaggle files<br/>SHA-256 verified)]
    S[Simulator<br/>known p_true]
  end
  subgraph Platform["MLOps platform (original team system)"]
    KF[Kafka] --> BR[Iceberg Bronze] --> SV[Silver] --> GD[Gold features] --> FS[(Feast + Redis)]
    AF[Airflow DAGs] -.-> BR
    ML[(MLflow)]
  end
  subgraph V2["churn_v2 (data-science layer)"]
    P[versioned splits<br/>+ manifests] --> X[experiments<br/>CV · Optuna · selection · calibration · threshold]
    X --> F[locked-test & external evaluation]
    F --> PM[SHAP · PSI/CSI · stress · backtest]
    F --> B[[ModelBundle<br/>pipeline + calibrator + threshold]]
    B --> G[governance<br/>Gates A–F · approval · rollback]
  end
  subgraph Serving
    API[FastAPI] --> LOG[(prediction log)] --> DR[drift endpoint]
    API --> PR[Prometheus / Grafana / Loki]
  end
  K --> P
  S --> P
  S --> KF
  B --> API
  FS --> API
  G --> ML
```

Details: [`docs/v2/SYSTEM_ARCHITECTURE_V2.md`](docs/v2/SYSTEM_ARCHITECTURE_V2.md). The original platform is documented in [`docs/V1_SYSTEM_DOCUMENTATION.md`](docs/V1_SYSTEM_DOCUMENTATION.md).

## Data

| Dataset | Rows | Role | Notes |
|---|---|---|---|
| Kaggle `customer-churn-data`, training file | 440,832 | development (train / validation / calibration / locked test) | rule-labelled: the union of 4 rules covers 51.1% of the training split at 100% churn |
| Kaggle testing file | 64,374 | **external distribution-shift test only** | different labelling rules; PSI up to 0.38 vs training |
| Simulator (`churn_v2.data.sources`) | 100,000 | ground-truth-controlled experiments | `p_true` known; 5 signal and 5 noise features |
| Simulated 30-day stream | 150,000 | monitoring and simulation-based backtesting | injected gradual drift |

- The Kaggle data is **not redistributed** (licence not verified). It is downloaded by the user and verified by SHA-256.
- All datasets pass schema validation, with no missing values and no duplicate ids.
- See [`DATASET_CARD`](docs/v2/DATASET_CARD.md), [`DATA_DICTIONARY`](docs/v2/DATA_DICTIONARY.md) and [`DATA_QUALITY_REPORT`](docs/v2/DATA_QUALITY_REPORT.md).

## Methodology

### Experimental design and leakage prevention
- Stratified **60 / 15 / 10 / 15** split into train / validation / calibration / locked test, with content-hash manifests.
- CV, HPO, feature selection and resampling run **inside fold-safe pipelines on training data only**.
- The validation split is used for early stopping and for model, calibration and threshold selection. Its metrics are optimistic, and this is disclosed.
- The test split is opened through a logged `TestSetGuard`, once for evaluation.
- Protocol: [`EXPERIMENTAL_PROTOCOL`](docs/v2/EXPERIMENTAL_PROTOCOL.md).

### EDA and statistical analysis
- Mann–Whitney U and χ² tests with effect sizes (rank-biserial, Cramér's V), Holm and Benjamini–Hochberg corrections, mutual information, and Wilson CIs.
- On simulated data the tests make **10/10** correct signal-vs-noise decisions.
- Reports: [`EDA_REPORT`](docs/v2/EDA_REPORT.md), [`STATISTICAL_ANALYSIS_REPORT`](docs/v2/STATISTICAL_ANALYSIS_REPORT.md). Executed notebooks are in `churn_v2/notebooks/`.

### Feature engineering and feature selection
- A row-wise `FeatureEngineer` (ratios, log, interactions, fixed-edge bins) and an ablation study. The engineered features helped logistic regression on Kaggle (+0.0135 CV AUC) but were not adopted under the pre-registered rule.
- Six selectors run inside CV: variance, correlation, mutual information, RFECV, L1 and tree importance. Fold stability is measured with Jaccard similarity.

![Feature selection](docs/v2/figures/feature_selection_comparison_simulated.png)

### Class imbalance
- Strategies compared: class weights, random over- and under-sampling, SMOTENC, plus a controlled 12.7%-prevalence experiment.
- **No strategy materially improved AUC or PR-AUC** (largest gain +0.0006). Re-weighting doubled the Brier score (0.103 → 0.217).
- Expected-cost thresholds are used instead.
- Report: [`CLASS_IMBALANCE_AND_THRESHOLD_REPORT`](docs/v2/CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md).

### Models, cross-validation and hyperparameter optimisation
- Models: `DummyClassifier`, logistic regression, decision tree, random forest, XGBoost, LightGBM, CatBoost.
- 5-fold stratified CV, then Optuna TPE with fixed budgets.
- Selection uses validation ROC-AUC with paired-bootstrap tie-breaking (then log loss).
- Reports: [`MODEL_COMPARISON_REPORT`](docs/v2/MODEL_COMPARISON_REPORT.md), [`HYPERPARAMETER_OPTIMIZATION_REPORT`](docs/v2/HYPERPARAMETER_OPTIMIZATION_REPORT.md).

![Model comparison](docs/v2/figures/model_comparison.png)

### Evaluation and calibration
- **Discrimination:** ROC-AUC, Gini, KS (score separation), PR-AUC.
- **Threshold metrics:** precision, recall, specificity, F1, MCC.
- **Probability quality:** log loss, Brier, ECE (reported with its estimator noise floor), calibration slope and intercept.
- Uncertainty is quantified with bootstrap CIs and paired bootstrap.
- Platt and isotonic calibration are fitted on the calibration split. "No calibration" is kept unless it is beaten on validation.
- Report: [`MODEL_CALIBRATION_REPORT`](docs/v2/MODEL_CALIBRATION_REPORT.md).

![Calibration under shift](docs/v2/figures/calibration_internal_vs_external_kaggle.png)

### Explainability, fairness and stress testing
- SHAP (Linear / Tree explainers), permutation importance, PDP / ICE and logistic-regression odds ratios. On simulated data the explanations recover the generating formula.
- Group metrics with Wilson CIs: demographic parity, equal opportunity and equalized-odds gaps. These are descriptive, not a compliance assessment.
- 14 stress scenarios: missingness, covariate shift, outliers, unknown categories, corruption, prevalence shift.
- Reports: [`EXPLAINABLE_AI_REPORT`](docs/v2/EXPLAINABLE_AI_REPORT.md), [`MODEL_FAIRNESS_REPORT`](docs/v2/MODEL_FAIRNESS_REPORT.md), [`STRESS_TEST_REPORT`](docs/v2/STRESS_TEST_REPORT.md).

<img src="docs/v2/figures/shap_summary_simulated.png" width="48%"/> <img src="docs/v2/figures/pdp_ice_simulated.png" width="48%"/>

### Stability and drift
- PSI / CSI with fixed reference bins; KS and χ² tests with Bonferroni correction; missingness drift.
- Performance monitoring is computed only when labels exist. Concept drift is not claimed without labels.
- On the simulated 30-day stream the first alert fires on day 6. AUC stays stable while ECE rises from 0.013 to 0.083.
- Reports: [`MODEL_STABILITY_REPORT`](docs/v2/MODEL_STABILITY_REPORT.md), [`DRIFT_MONITORING_REPORT`](docs/v2/DRIFT_MONITORING_REPORT.md), [`TEMPORAL_VALIDATION_AND_BACKTESTING_REPORT`](docs/v2/TEMPORAL_VALIDATION_AND_BACKTESTING_REPORT.md) (simulation-based only).

![Monitoring stream](docs/v2/figures/monitoring_stream_simulated.png)

## Verified results

| Result | Value | Source |
|---|---|---|
| Synthetic locked test, logistic regression (n = 15,001) | ROC-AUC **0.6668** [0.658, 0.675]; Bayes reference on the same rows 0.6674 (paired difference −0.0007, not significant; population ≈ 0.670); Gini 0.334; KS 0.245 | `results/simulated/final_results.json`, `results/metric_verification.json` |
| Synthetic probability quality | ECE 0.009 (noise floor 0.0072); mean \|p̂ − p_true\| 0.013 [0.0130, 0.0133] | same |
| Feature selection vs truth (synthetic) | L1: 5/5 signal features, Jaccard 1.00, no AUC loss; MI selection unstable (Jaccard 0.54) | `results/simulated/stage_features.csv` |
| Kaggle internal locked test (XGBoost) | AUC 1.000, an **artefact of rule-based labels** | `results/kaggle/final_results.json` |
| Kaggle external file | AUC **0.658** [0.655, 0.661]; ECE **0.495**; mean predicted 0.969 vs observed 0.474 | same |
| Label-free shift detection | score PSI **1.21**; 2 major + 3 moderate feature shifts | `results/kaggle/stability_summary.json` |
| Simulation-based backtest | rolling-window retraining keeps ECE at 0.024 vs 0.063 frozen (last 5 days) | `results/simulated/temporal_validation.json` |
| SQL / PySpark parity with pandas | max abs diff 0.0 / 8.9e-16 | `results/sql/`, `results/spark_pipeline_results.json` |
| Serving latency (in-process TestClient, no network) | p50 23–26 ms; 1,000-record batch 0.09–0.12 s | `results/serving_benchmark_*.json` |

**Negative results are reported deliberately:**
- Resampling did not help.
- Calibration was not needed in distribution.
- No selector beat the full feature set.
- The original validation gate missed the external failure.

## Model governance and model risk management

| Gate | Purpose |
|---|---|
| A — Data quality | disjoint splits, schema validation, verified split manifest, single logged test access |
| B — Discrimination | AUC floor, CI above random, KS, PR-AUC above prevalence |
| C — Calibration | ECE, Brier below the no-skill baseline, calibration slope / intercept |
| D — Stability and robustness | internal PSI, segment AUC / ECE, strict missing-input rejection, **evidence from the target population** |
| E — Deployment reliability | artifact checksum, reload consistency, serialized calibrator, no silent defaults |
| F — Human approval | named reviewer (placeholders rejected), audit trail, rollback readiness |

Current status:
- In-distribution scopes: **PENDING_HUMAN_APPROVAL**.
- Kaggle external population: **BLOCKED**.
- Populations without a sample: **NOT_VERIFIED**.
- **No model is approved for production.**

Champions created by an earlier demo run with a placeholder reviewer were revoked; the audit history is preserved.

See [`MODEL_APPROVAL_POLICY`](docs/v2/MODEL_APPROVAL_POLICY.md), [`MODEL_CARD`](docs/v2/MODEL_CARD.md), [`MODEL_RISK_REGISTER`](docs/v2/MODEL_RISK_REGISTER.md), [`MODEL_VALIDATION_REPORT`](docs/v2/MODEL_VALIDATION_REPORT.md) and the [`independent audit`](docs/v2/FINAL_INDEPENDENT_AUDIT.md).

## SQL, PySpark and MLOps

- **SQL:** ANSI queries with CTEs and window functions (data quality, segments, deciles, feature extraction, daily monitoring) in [`churn_v2/sql/queries.sql`](churn_v2/sql/queries.sql). They were executed on **DuckDB**; they are written to be Trino-compatible but were not run on Trino.
- **PySpark:** a Bronze→Silver→Gold pipeline with schema enforcement, quarantine, window features and partitioning, run in **local mode** only. Output matches pandas. At this data size it is 20–40× slower than pandas.
- **MLOps:**
  - MLflow lineage: dataset / split hashes, git commit, environment.
  - A serialized `ModelBundle` served by FastAPI: explicit `probability_churn`, `confidence` and `threshold`; record-level batch errors; readiness probe.
  - Prometheus metrics, and Feast definitions for online features.
  - GitHub Actions: tests, image builds, Trivy. Image publishing requires a tag or an explicit manual input.

## Automated testing

| Suite | Command | Result |
|---|---|---|
| churn_v2 (49 unit + 4 integration, incl. PySpark parity) | `cd churn_v2 && python -m pytest tests` | 53 passed |
| Serving API | `python -m pytest serving_pipeline/tests` | 29 passed |
| Legacy model pipeline | `cd model_pipeline && PYTHONPATH=. python -m pytest src/tests` | 30 passed |

All suites also run in GitHub Actions on pull requests. Details: [`TEST_AND_VALIDATION_REPORT`](docs/v2/TEST_AND_VALIDATION_REPORT.md).

## Reproduce

Commands were executed on Windows 11 with Git Bash and Python 3.11. On Linux/macOS use `.venv/bin/python`.

| Profile | Prerequisites | Resources | Expected output |
|---|---|---|---|
| **A — Quick start** | Python 3.11, `uv` | venv ≈ 1.8 GB; < 1 GB RAM; ≈ 2 s run | demo bundle, predictions and metrics on small **simulated** data |
| **B — Data-science reproduction** | A + the Kaggle files + Java 17 (Spark) | data 29 MB; ≈ 1.5–2.5 h on a 6-core laptop | regenerates `docs/v2/results/**` |
| **C — Full MLOps stack** | Docker Desktop (WSL2), Compose ≥ 2.17 | estimate: ≥ 12–16 GB free RAM, ≥ 20 GB disk | running platform; **not executed for V2** |

**Profile A** (verified in a fresh clone with a fresh virtual environment):
```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r churn_v2/requirements-lock.txt
uv pip install --python .venv/Scripts/python.exe --no-deps -e churn_v2
.venv/Scripts/python.exe -m churn_v2.pipelines.quickstart
cd churn_v2 && ../.venv/Scripts/python.exe -m pytest tests/unit -q
```

**Profile B:**
```bash
# Kaggle files: kagglehub.dataset_download("mohamed444ashraf/customer-churn-data"), or set CHURN_V2_KAGGLE_DIR
python -m churn_v2.pipelines.prepare_data
python -m churn_v2.pipelines.run_eda
for t in simulated kaggle; do
  python -m churn_v2.pipelines.experiments --track $t --stage all
  python -m churn_v2.pipelines.post_model  --track $t --stage all
  python -m churn_v2.governance.mlflow_adapter    --track $t
  python -m churn_v2.governance.deployment_review --track $t
done
python -m churn_v2.pipelines.metric_verification
```

`--stage final` opens the locked test split. Re-running it is logged in `test_access_log.jsonl`.

**Profile C:** `infra/docker/run.sh` and `serving_pipeline/docker-compose.yml`. Blockers and acceptance criteria are in [`FINAL_PROJECT_CLOSURE_REPORT`](docs/v2/FINAL_PROJECT_CLOSURE_REPORT.md) §4. Guide: [`REPRODUCIBILITY_GUIDE`](docs/v2/REPRODUCIBILITY_GUIDE.md).

## Limitations

- **Data:** no real customer data. The Kaggle data is rule-labelled and the simulator is a known synthetic process. There are no real timestamps, so temporal validation is simulation-based only.
- **Infrastructure:** Kafka, Airflow, Iceberg / Nessie / Trino, Feast with Redis, the MLflow server and Prometheus / Grafana / Loki were **not executed** for V2. Images were built in CI only.
- **Security:**
  - The serving API has no authentication and no request-body limit, and it loads pickled bundles.
  - Dependency vulnerabilities in the original serving requirements are addressed on a separate, unmerged remediation branch (code-scanning alerts 898 → 45; validated in CI and in-process, not in containers).
- **Governance:** approval and registry checks use a local file-based registry and MLflow with a file store. No model has a real production approval.
- Full list: [`KNOWN_LIMITATIONS`](docs/v2/KNOWN_LIMITATIONS.md), [`MODEL_LIMITATIONS`](docs/v2/MODEL_LIMITATIONS.md).

## Future work

- Run the containerized end-to-end smoke test (16 steps), and Feast with Redis.
- Complete the dependency remediation, including an Airflow 3.3.x upgrade with DB migration.
- Validate on a real dataset with genuine observation and outcome windows (true out-of-time validation).
- Add capacity-constrained targeting policies alongside the cost threshold.

## Attribution, AI assistance and licence

- **Original system (V1):** upstream `aio2025-mlops-project01` and the CNM team repository. The authors are visible in the git history.
- **V2** (the `churn_v2/` package, documentation, legacy fixes and governance) was developed **with an AI coding assistant under the repository owner's direction**. The results are project-level and do not claim individual authorship of specific modules. See [`CONTRIBUTION_AND_AI_ASSISTANCE_LOG`](docs/v2/CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md).
- **Licence:** [Apache-2.0](LICENSE). The Kaggle dataset is not included; obtain it from Kaggle under its own terms.
