# Model Evaluation Report

- **Code:** `evaluation/metrics.py` (all metrics), `evaluation/bootstrap.py` (stratified bootstrap, 500 resamples), `evaluation/segments.py`, `pipelines/experiments.py::stage_final`.
- **Results:** `docs/v2/results/<track>/final_results.json`, `final_deciles_*.csv`, `final_segments_*.csv`, `docs/v2/results/SEGMENT_EVALUATION.csv`.
- **Protocol:** the locked test split was opened once for evaluation, via `TestSetGuard("final_evaluation")` (`test_access_count = 1` in both tracks). It was read once more, after all decisions were frozen, for a descriptive PSI comparison (`descriptive_stability`, logged in `test_access_log.jsonl`). The Kaggle external file was also evaluated once. Nothing was changed afterwards.

## 1. Final results

### Simulated track — selected model: Logistic Regression (uncalibrated), operating threshold 0.21

| Metric | Validation (n = 14,999) | **Locked test (n = 15,001)** | Bayes-optimal on the same test rows (uses `p_true`) |
|---|---|---|---|
| ROC-AUC [95% CI] | 0.6765 [0.668, 0.685] | **0.6668 [0.658, 0.675]** | 0.6674 |
| Gini | 0.353 | 0.334 | — |
| KS (discrimination) | 0.263 | 0.245 | — |
| PR-AUC | 0.715 | 0.711 | — |
| Log loss | 0.636 | 0.641 | 0.641 |
| Brier [95% CI] | 0.2230 | **0.2254 [0.2233, 0.2274]** | 0.2251 |
| ECE | 0.0096 | **0.0093** | — |
| Calibration intercept / slope | −0.013 / 1.045 | −0.008 / 0.989 | — |
| Mean \|p̂ − p_true\| | 0.013 | **0.013** | 0 |
| @ threshold 0.21: precision / recall / specificity / F1 / MCC | 0.565 / 0.999 / 0.013 / 0.721 / 0.076 | 0.564 / 0.999 / 0.011 / 0.721 / 0.064 | F1 0.721 |
| @ 0.5: accuracy / F1 | 0.635 / 0.701 | 0.628 / 0.698 | — |

The model is statistically indistinguishable from the Bayes reference on the same rows: test AUC 0.6668 vs 0.6674; paired bootstrap difference −0.0007, 95% CI [−0.0015, +0.0002]; Brier 0.2254 vs 0.2251. The Bayes reference is a **finite-sample** quantity with its own CI ([0.659, 0.676]), not an absolute bound. The model exceeds it in 4.8% of bootstrap resamples, and the population-level value is ≈ 0.670. The measured ECE of 0.009 should be read against the ECE noise floor of the perfectly calibrated `p_true` on the same rows (0.0072, quantile-10 bins). ECE also varies from 0.0055 to 0.0134 with the binning scheme (`results/metric_verification.json`). Its probabilities are within 1.3 percentage points of the true churn probability on average. Low accuracy and F1 here are a property of the noisy data-generating process, not a modelling failure.

### Kaggle track — selected model: XGBoost (uncalibrated), operating threshold 0.47

| Metric | Validation | Locked test (n = 66,126) | **External Kaggle testing file (n = 64,374)** |
|---|---|---|---|
| ROC-AUC [95% CI] | 1.0000 | 1.0000 [0.999999, 1.0] | **0.658 [0.655, 0.661]** |
| Gini / KS | 1.000 / 0.9998 | 1.000 / 0.9999 | 0.316 / 0.295 |
| PR-AUC | 1.000 | 1.000 | 0.571 |
| Log loss | 0.0008 | 0.0005 | **12.80** |
| Brier [95% CI] | 0.0001 | 0.0001 | **0.496 [0.495, 0.498]** |
| ECE | 0.0002 | 0.0001 | **0.495** |
| Mean predicted vs prevalence | 0.567 / 0.567 | 0.567 / 0.567 | **0.969 / 0.474** |
| Precision / recall / specificity | 1.000 / 0.9998 / 1.000 | 1.000 / 0.9999 / 1.000 | 0.488 / 0.999 / **0.058** |
| Accuracy / MCC | 0.9999 / 0.9998 | 1.000 / 0.9999 | 0.503 / 0.162 |

**Interpretation**
- In distribution, the model reproduces the training file's labelling rules perfectly. Under the external file's different rules it predicts churn for nearly everyone (mean predicted P = 0.97 vs 0.47 actual). The predictions are extremely over-confident (log loss 12.8).
- The ranking still carries some signal (AUC 0.658). The legacy V1 claim of "test accuracy ~0.97" is reproduced only in distribution. Out of distribution, accuracy is 0.503.
- The monitoring layer flags this shift before labels arrive: score PSI 1.21, two features with major CSI (`MODEL_STABILITY_REPORT.md`).

## 2. Lift and gains (deciles by descending score)

**Simulated test:**

| Decile | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Churn rate | 0.809 | 0.707 | 0.657 | 0.593 | 0.303 |
| Lift | 1.44 | 1.26 | 1.17 | 1.06 | 0.54 |
| Cumulative gain | 14.4% | 27.0% | 38.7% | 60.6% | 100% |

Lift is modest (top-decile lift 1.44), which is consistent with an AUC of 0.67.

**Kaggle external:** 73.1% of customers receive a score of exactly 1.0 (95.0% score ≥ 0.999), so the deciles cannot rank them (ties are ordered arbitrarily). The top four deciles have a lift below 1 (0.71–0.73). Score saturation destroys usable ranking under shift.

## 3. Segment-level evaluation

See `MODEL_FAIRNESS_REPORT.md` for group metrics with CIs. Summary for the simulated test:
- Segment AUC ranges from 0.645 (Quarterly contract) to 0.682 (age 18–30).
- Segment ECE is ≤ 0.032 for all segments except total_spend 900+ (ECE 0.052, n = 965, the smallest segment).

## 4. Error analysis

- **False negatives (simulated, threshold 0.21):** there are 10 FNs out of 8,423 churners in the test split. All 10 have an Annual contract, with mean support calls 0.9 (test average 5.0), payment delay 2.4 (15.0), usage 21.6 (15.5) and tenure 46.5 (30.5). Their mean predicted P is 0.18 and their mean true P is 0.17, so the model is right about their low risk. These churns are irreducible noise of the Bernoulli process.
- **False positives:** specificity is 0.011, a direct consequence of the 5:1 cost assumption. Cost-sensitivity is analysed in `CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md` §5.
- **Kaggle external false positives:** 94% of non-churners are flagged. The shifted file contains many customers whose features fall inside the training file's "100% churn" rules but who did not churn there (e.g. support calls > 5 → 61% churn instead of 100%).

## 5. Threshold sensitivity

Full grid in `<track>/stage_threshold_grid.csv` (threshold 0.01–0.99 with precision, recall, specificity, F1, MCC and expected cost).
