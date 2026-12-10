# Temporal Validation and Backtesting Report

## 1. Eligibility check

| Requirement | Kaggle files | Simulated stream |
|---|---|---|
| Prediction timestamp | ✗ none | ✓ simulated day |
| Observation / outcome window | ✗ undocumented | ✗ (labels are drawn on the same day) |
| Historical feature snapshots | ✗ one snapshot per customer | ✓ new customers each day |
| Real history | ✗ | ✗ (simulation) |

- **Kaggle track:** NOT_APPLICABLE (`kaggle/temporal_validation.json`). No out-of-time validation is claimed on Kaggle data. V1's `prepare_feast_data.py` generated random timestamps; V2 explicitly rejects that approach (TDL-015).
- **Simulated track:** simulation-based validation only. It tests that the *pipeline* behaves correctly under time-ordered evaluation and gradual drift. It is **not** historical real-world backtesting.

A public churn dataset with genuine event timestamps would be needed for real out-of-time validation. None was added, to keep the scope controlled; this is proposed as future work.

## 2. Simulation-based backtest

- **Code:** `pipelines/post_model.py::stage_temporal`.
- **Results:** `simulated/temporal_backtest.csv`, `temporal_validation.json`.
- **Figure:** `docs/v2/figures/temporal_backtest_simulated.png`.

**Setup.** The stream covers 30 simulated days × about 5,000 customers, with gradual drift (support_calls +3, payment_delay +6, churn intercept +0.08). Logistic Regression (the selected family) is evaluated on each test day k = 7…29 under three strategies:
- **frozen:** trained once on days 0–6
- **rolling 7-day:** retrained daily on days k−7…k−1
- **expanding:** retrained daily on days 0…k−1

Training always uses strictly earlier days, so there is no look-ahead.

| Strategy | Mean AUC (23 test days) | Mean Brier | Mean ECE | Last 5 days: AUC / Brier / ECE |
|---|---|---|---|---|
| frozen (first 7 days) | 0.6803 | 0.1983 | 0.0424 | 0.6894 / 0.1795 / **0.0632** |
| rolling 7-day | 0.6801 | **0.1967** | **0.0215** | 0.6892 / **0.1758** / **0.0242** |
| expanding | 0.6804 | 0.1971 | 0.0277 | 0.6894 / 0.1767 / 0.0347 |

**Findings**
- All strategies rank equally well (AUC within 0.0003). Drift here changes base rates and feature distributions, not the ranking structure.
- Calibration separates them. The frozen model's ECE grows to 0.063 by the end, the rolling window keeps it at 0.024, and the expanding window sits in between (it dilutes recent data with old data).
- **Implication for retraining policy:** under gradual drift, a recency-weighted retraining window maintains calibrated probabilities. The trigger should be monitored calibration / score PSI (see `DRIFT_MONITORING_REPORT.md`), with promotion still going through the approval gate.
