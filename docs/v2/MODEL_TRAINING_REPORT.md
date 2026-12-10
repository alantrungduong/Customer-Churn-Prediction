# Model Training Report

- **Code:** `churn_v2/src/churn_v2/models/registry.py`, `models/training.py`, `pipelines/experiments.py` (stages `baseline`, `hpo`, `select`).
- **Results:** `docs/v2/results/<track>/stage_baseline.csv`, `stage_hpo.csv`, `stage_select_*.csv`, `docs/v2/results/MODEL_COMPARISON.csv`.

## 1. Models

`DummyClassifier(prior)` baseline plus the six V1 algorithms: Logistic Regression, Decision Tree, Random Forest, XGBoost 2.1.4, LightGBM, CatBoost. All are built by one config-driven factory (`build_pipeline`) behind the same fold-safe preprocessing.

## 2. Training strategy

| Element | Implementation |
|---|---|
| Fitting data | training split (60%) |
| Cross-validation | stratified 5-fold (baseline/features), 3-fold (HPO), on training data only; Kaggle on a 60k stratified subsample (TDL-016) |
| Early stopping | XGBoost / LightGBM / CatBoost: 50 rounds on the **validation** split (unit test proves test rows are never passed) |
| Seeds | global seed 20261210 for models, CV, Optuna |
| Class weighting | not used in final models (see `CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md`) |
| Feature set | 10 raw features; engineered features rejected by the pre-registered rule; no selector improved validation AUC |

## 3. Baseline (default hyper-parameters)

| Track | Model | CV AUC (mean ± SD) | Val AUC | Val log loss | Val ECE | Fit time (s) | Single-row latency (ms) | Size (KB) |
|---|---|---|---|---|---|---|---|---|
| Simulated | Dummy | 0.500 ± 0.000 | 0.500 | 0.686 | 0.000 | 0.08 | 5.4 | 6 |
| Simulated | Logistic Regression | **0.669 ± 0.002** | 0.677 | **0.636** | 0.010 | 0.15 | 7.3 | 7 |
| Simulated | Decision Tree | 0.653 ± 0.003 | 0.663 | 0.644 | 0.011 | 0.25 | 6.2 | 16 |
| Simulated | Random Forest | 0.664 ± 0.002 | 0.674 | 0.639 | 0.018 | 3.38 | 62.1 | 42,210 |
| Simulated | XGBoost | 0.660 ± 0.002 | 0.675 | 0.638 | 0.011 | 1.05 | 9.8 | 423 |
| Simulated | LightGBM | 0.661 ± 0.003 | 0.676 | 0.637 | 0.009 | 0.52 | 6.6 | 358 |
| Simulated | CatBoost | 0.665 ± 0.002 | 0.676 | 0.637 | 0.014 | 2.03 | 6.6 | 271 |
| Kaggle | Dummy | 0.500 | 0.500 | 0.684 | 0.000 | 0.57 | 6.6 | 6 |
| Kaggle | Logistic Regression | 0.960 ± 0.002 | 0.960 | 0.242 | 0.013 | 0.69 | 6.5 | 7 |
| Kaggle | Decision Tree | 0.986 ± 0.002 | 0.986 | 0.081 | 0.000 | 0.95 | 7.1 | 8 |
| Kaggle | Random Forest | 0.9998 ± 0.0001 | 0.9999 | 0.039 | 0.027 | 19.3 | 67.3 | 10,870 |
| Kaggle | XGBoost | 1.0000 | 1.0000 | 0.002 | 0.001 | 8.0 | 14.3 | 617 |
| Kaggle | LightGBM | 1.0000 | 1.0000 | 0.001 | 0.000 | 3.7 | 9.7 | 1,038 |
| Kaggle | CatBoost | 1.0000 | 1.0000 | 0.001 | 0.000 | 13.0 | 7.2 | 1,037 |

Latency here is in-process `predict_proba` on one row. Model size is the serialized pipeline.

## 4. Reading these results

- **Simulated:** every non-trivial model is within 0.016 AUC of the finite-sample Bayes reference (about 0.67–0.68 on validation). The additive data-generating process favours Logistic Regression.
- **Kaggle:** tree ensembles reach AUC ≈ 1.0 because the labels are deterministic rules (TDL-003). This is *not* evidence of real-world predictive skill. LR is lower (0.960) because it cannot represent hard thresholds on raw features.
