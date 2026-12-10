# Drift Monitoring Report

## 1. Terminology used in code and docs

| Term | Meaning | Observable without labels? | Implemented as |
|---|---|---|---|
| Data drift | P(X) changes | yes | CSI per feature + KS / χ² tests with Bonferroni correction |
| Prediction drift | distribution of model scores changes | yes | score PSI + KS on scores |
| Missingness / data-quality drift | missing rate or invalid values change | yes | missing rate reference vs current; validation errors |
| Performance degradation | AUC / ECE worsen | **only with delayed labels** | `performance_current`, `auc_drop` when `y_cur` is supplied |
| Concept drift | P(y \| X) changes | **only with labels** | not claimed; inferred only when performance degrades without matching data drift |

**Alert policy (`drift_report`):**
- `warning` if any moderate CSI or moderate score PSI.
- `alert` if any major CSI / score PSI, or an AUC drop > 0.05 when labels exist.

**Recommendation text:** alert → "Retrain a challenger and run the full validation/promotion gate. **Do not auto-promote.**"

## 2. Simulated 30-day stream (simulation-based; seed 202)

The drift injected over 30 days is linear: support_calls +3, payment_delay +6, churn intercept +0.08. `age` was not shifted and acts as a negative control. The monitored model is the simulated-track bundle (LR). Labels are available in simulation, so performance can also be shown.

| Day | Status | Score PSI | CSI support_calls | CSI payment_delay | CSI age (control) | Observed churn | Mean predicted | ECE | AUC |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ok | 0.001 | 0.001 | 0.001 | 0.000 | 0.564 | 0.560 | 0.013 | 0.675 |
| 4 | ok | 0.003 | 0.003 | 0.031 | 0.004 | 0.573 | 0.567 | 0.022 | 0.679 |
| **6** | **alert** | 0.047 | **0.674** | 0.018 | 0.001 | 0.621 | 0.593 | 0.028 | 0.677 |
| 11 | alert | 0.076 | 0.674 | 0.088 | 0.001 | 0.633 | 0.601 | 0.032 | 0.672 |
| 16 | alert | 0.213 | 1.364 | 0.718 | 0.003 | 0.678 | 0.628 | 0.058 | 0.694 |
| 21 | alert | 0.303 | 1.397 | 0.760 | 0.002 | 0.705 | 0.640 | 0.065 | 0.683 |
| 30 | alert | 0.561 | 2.115 | 1.510 | 0.004 | 0.748 | 0.666 | 0.083 | 0.701 |

**Findings**
- The first alert came on simulated day 6, when the integer feature support_calls first shifted by one unit. Discrete features produce step changes in CSI.
- The negative control (age) stayed at CSI ≤ 0.004 for all 30 days, so there were no false alarms on undrifted features.
- AUC did **not** degrade (0.67–0.70), but **calibration did**: ECE rose from 0.013 to 0.083, and the gap between observed churn and mean predicted widened to 8 percentage points by day 30. Ranking-only monitoring would miss this. The intercept shift is a concept change (P(y|X) moved), which is visible only because labels exist in simulation.
- Output: `docs/v2/figures/monitoring_stream_simulated.png`.

## 3. Serving integration

- The API logs every prediction to one configurable `PRODUCTION_LOG_PATH`, with canonical feature names, `probability_churn`, `predicted_class`, threshold, model source and a UTC timestamp.
- `GET /monitor/drift` computes `drift_report` against `REFERENCE_DATA_PATH`. Arbitrary file paths are no longer accepted (`SERVING_VALIDATION_AND_SECURITY_REPORT.md`).
- Ground-truth linkage is possible through the optional `customer_id` column, but no label feed exists in this project.
- **Not implemented:** scheduled execution (no running Airflow) and push alerting (Alertmanager / Slack). Alerts are produced as report status only.
