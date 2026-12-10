# Feature Engineering Report

- **Code:** `churn_v2/src/churn_v2/features/engineering.py` (row-wise transformer) and `features/preprocessing.py` (fold-safe `ColumnTransformer`).
- **Results:** `docs/v2/results/<track>/stage_features.csv` (rows with `selector == none`).
- **Protocol:** 5-fold stratified CV on the training split. Kaggle uses a 60k stratified subsample (TDL-016).

## 1. What changed vs V1

| Aspect | V1 | V2 |
|---|---|---|
| Categorical encoding | `LabelEncoder` (alphabetical codes) fitted on all rows before the split | One-hot with `handle_unknown="ignore"`, fitted inside the pipeline; ordinal only with business order |
| Scaling | none (even for LR) | `StandardScaler` for LR; none for trees; `RobustScaler` available |
| Imputation | none (the pipeline crashed on missing values) | median / most-frequent, learnt on training folds (exercised by stress tests) |
| Engineered features | computed in a notebook, **never used in training** | 7 numeric + 2 binned features in a tested transformer, evaluated by ablation |
| Unknown categories | crash in `LabelEncoder.transform` | encoded as all-zero one-hot and reported as a warning by `ModelBundle.validate_input` |
| Training–serving consistency | encoders pickled separately | entire preprocessing serialized inside the `ModelBundle` (offline = online, tested) |

The engineered features are ratios (tenure/age, spend/usage, calls/tenure, spend/tenure), `log1p(spend)`, the interaction `calls × delay`, `usage/recency`, and fixed-edge bins of tenure and spend (see `DATA_DICTIONARY.md`). Fixed edges are used instead of quantiles so that no statistic needs fitting.

## 2. Ablation: original vs original + engineered (no selection)

| Track | Model | CV AUC original | CV AUC + engineered | Δ | CV SD | Δ > 1 SD? |
|---|---|---|---|---|---|---|
| Kaggle | Logistic Regression | 0.9602 | **0.9738** | **+0.0135** | 0.0019 | yes |
| Kaggle | LightGBM | 0.99998 | 0.99998 | 0.0000 | 0.00003 | no |
| Simulated | Logistic Regression | 0.6687 | 0.6689 | +0.0002 | 0.0021 | no |
| Simulated | LightGBM | 0.6612 | 0.6615 | +0.0003 | 0.0025 | no |

**Decision (pre-registered rule TDL-011):** engineered features are **not** adopted for the shared pipeline on either track. The rule requires a gain greater than 1 CV-SD for both LR and LightGBM.

**Interpretation**
- *Kaggle / LR:* the gain is real and large. The labels follow hard thresholds (e.g. support calls > 5), which a linear model on raw features cannot represent. Interactions and ratios approximate them, and log loss falls from 0.242 to 0.190. Trees already represent the thresholds exactly, so they gain nothing.
- *Simulated:* the true process is additive in the raw features (`p_true` is linear before clipping), so engineered features add no information. This is the expected null result, and it confirms that the ablation does not produce spurious gains.
- A linear-only deployment on Kaggle-like data should include the engineered features. This is recorded as a model-specific recommendation, not applied globally.

## 3. Validation of the transformations

- Row-wise property: the output for a row does not depend on other rows (test `test_feature_engineer_is_rowwise`).
- All engineered values are finite on all datasets (guards `max(·, 1)` in denominators).
- The scaler is fitted on training rows only (test `test_scaler_statistics_come_from_training_rows_only`).
- SQL and PySpark implementations of the same features match pandas exactly: max abs diff 0.0 (`SQL_ANALYTICS_REPORT.md`, `PYSPARK_DATA_PROCESSING_REPORT.md`).

## 4. Not implemented (with reasons)

- **Temporal / aggregation features** (e.g. rolling usage): the data has one snapshot per customer and no event history.
- **Target encoding:** one-hot is sufficient for 2–3 levels per category, and target encoding would add leakage risk.
