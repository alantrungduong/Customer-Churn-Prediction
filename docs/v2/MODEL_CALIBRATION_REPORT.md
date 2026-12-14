# Model Calibration Report

- **Code:** `evaluation/calibration.py` (`ProbabilityCalibrator`: none / sigmoid / isotonic), `evaluation/metrics.py` (ECE, intercept/slope, reliability table), `pipelines/experiments.py::stage_calibrate`.
- **Results:** `<track>/stage_calibration.csv`, `calibration_curves.json`, `calibration_choice.json`.
- **Figures:** `docs/v2/figures/calibration_reliability_<track>.png`, `calibration_internal_vs_external_kaggle.png`.

## 1. The V1 defect and the fix

V1 returned `max(p, 1−p)` as "probability", which is the confidence of the predicted label and not P(churn). V2's `ModelBundle.predict_frame` returns:
- `probability_churn_raw`
- `probability_churn` (calibrated)
- `predicted_class`
- `confidence`
- `threshold`

Unit tests verify the probability range, the positive-class column mapping, the class/threshold consistency, the confidence semantics, serialization round-trip and offline = online equality. The API returns the same fields (serving tests).

## 2. Protocol

- Calibrators are fitted **only on the calibration split** (10%), using the raw probabilities of the already-fitted model.
- The method is chosen on **validation** log loss. `none` is kept unless the improvement exceeds 0.001 (TDL-012).
- The test split never touches calibration.
- Methods: Platt/sigmoid on logit(p); isotonic regression (monotone, clipped).

## 3. Results (validation split)

### Simulated track (truth available: mean |p̂ − p_true|)

| Model | Method | AUC | Log loss | Brier | ECE | Intercept | Slope | MAE vs p_true |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | **none (chosen)** | 0.6765 | **0.6364** | 0.2230 | 0.0096 | −0.013 | 1.045 | **0.0131** |
| Logistic Regression | sigmoid | 0.6765 | 0.6364 | 0.2230 | 0.0098 | −0.006 | 1.043 | 0.0130 |
| Logistic Regression | isotonic | 0.6754 | 0.6371 | 0.2233 | 0.0103 | 0.001 | 1.010 | 0.0189 |
| LightGBM | none | 0.6762 | 0.6373 | 0.2233 | 0.0128 | −0.026 | 1.110 | 0.0171 |
| LightGBM | sigmoid | 0.6762 | 0.6370 | 0.2232 | 0.0085 | −0.007 | 1.055 | 0.0164 |
| LightGBM | isotonic | 0.6753 | 0.6368 | 0.2232 | 0.0114 | 0.000 | 1.018 | 0.0226 |
| Random Forest | none | 0.6746 | 0.6380 | 0.2237 | 0.0131 | −0.026 | 1.104 | 0.0244 |
| Random Forest | sigmoid | 0.6746 | 0.6378 | 0.2236 | 0.0098 | −0.009 | 1.059 | 0.0239 |

### Kaggle track

| Model | Method | Log loss | ECE | Slope |
|---|---|---|---|---|
| **XGBoost** | **none (chosen)** | **0.0008** | 0.0002 | 1.137 |
| XGBoost | sigmoid | 0.0008 | 0.0001 | 0.931 |
| XGBoost | isotonic | 0.0023 | 0.0000 | 0.723 |
| Random Forest | none → sigmoid | 0.0033 → 0.0003 | 0.0015 → 0.0001 | 2.72 → 1.13 |
| LightGBM | none → sigmoid | 0.0016 → 0.0009 | 0.0006 → 0.0001 | 1.61 → 0.92 |
| Logistic Regression | none → isotonic | 0.2420 → 0.2413 | 0.0128 → 0.0029 | 1.008 → 1.012 |

## 4. Findings

1. **Calibration was not needed for the selected models.** Logistic regression is well calibrated by construction (log-loss objective, correctly specified up to clipping). XGBoost in-distribution is too. Neither sigmoid nor isotonic improved validation log loss by more than 0.001, so `none` was kept. This rule worked as intended: it does not assume calibration always helps.
2. **Isotonic overfits small calibration sets.** On the simulated track it worsened the MAE versus the true probability for LR (0.013 → 0.019) and LightGBM (0.017 → 0.023), although its validation intercept/slope looked better. With truth available, the sigmoid map is the safer choice.
3. **Sigmoid fixes under-confident ensembles.** Random-forest slopes of 2.72 (Kaggle) and 1.10 (simulated) indicate probabilities squeezed toward the middle. Platt scaling brings them back to about 1.1 and cuts ECE by 90% (Kaggle).
4. **Calibration does not transfer under shift.** The Kaggle model with ECE 0.0001 on the internal test has ECE **0.495** on the external file (mean predicted 0.969 vs 0.474). A calibrator fitted on the development distribution cannot fix this. Recalibration on recent labelled data, or retraining, is required. This motivates monitoring calibration (ECE, mean predicted vs observed) when delayed labels arrive.
5. **Prevalence shift breaks calibration even when ranking holds.** In the simulated stress tests, resampling validation to 20% prevalence leaves AUC unchanged (0.676) but raises ECE from 0.010 to 0.329 (`STRESS_TEST_REPORT.md`).

## 5. Serving

The selected calibrator (here `none`) is serialized inside the `ModelBundle` together with the pipeline and the threshold. The API loads that bundle (`CHURN_V2_BUNDLE_PATH`), so serving uses exactly the evaluated model + calibrator + threshold. The serving consistency test verifies this.
