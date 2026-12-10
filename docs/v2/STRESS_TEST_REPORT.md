# Stress Test Report

- **Code:** `monitoring/stress.py` (scenarios), `pipelines/post_model.py::stage_stress`.
- **Results:** `<track>/stress_tests.csv`.
- **Base data:** the validation split of each track, scored by the final bundle.
- **Two inference modes:** **strict** (default; missing values raise `InferenceInputError`) and permissive (`allow_missing=True`; median / most-frequent imputation learnt on training data).

## Results

| Scenario | Strict mode | Simulated AUC / ECE / mean pred. | Kaggle AUC / ECE / mean pred. | Score PSI vs baseline (sim / Kaggle) |
|---|---|---|---|---|
| baseline | scored | 0.677 / 0.010 / 0.562 | 1.000 / 0.000 / 0.567 | 0 / 0 |
| 10% missing in all numeric features | **rejected** (loud failure) | 0.670 / 0.009 / 0.563 | 0.992 / 0.022 / 0.570 | 0.004 / 0.008 |
| 50% missing support_calls | **rejected** | 0.654 / 0.010 / 0.562 | 0.986 / 0.060 / 0.611 | 0.032 / 0.097 |
| payment_delay entirely absent | **rejected** | 0.663 / 0.010 / 0.564 | 0.990 / 0.012 / 0.555 | 0.013 / 0.010 |
| support_calls +2 | scored | 0.674 / **0.051** / 0.613 | 0.982 / **0.218** / 0.785 | 0.121 / **0.375** |
| payment_delay × 1.5 | scored | 0.674 / 0.031 / 0.593 | 0.983 / 0.142 / 0.709 | 0.044 / 0.135 |
| 5% total_spend outliers × 10 | scored | 0.675 / 0.009 / 0.566 | 0.999 / 0.001 / 0.566 | 0.001 / 0.000 |
| population: Monthly contracts only | scored | 0.652 / 0.010 / 0.632 | n/a (all churn) / 0.000 / 1.000 | 0.315 / 3.12 |
| population: tenure > 36 only | scored | 0.669 / 0.017 / 0.526 | 1.000 / 0.000 / 0.542 | 0.064 / 0.043 |
| unknown subscription "Enterprise" | scored + warning | 0.677 / 0.011 / 0.557 | 1.000 / 0.001 / 0.567 | 0.001 / 0.010 |
| usage_frequency shuffled (corruption) | scored | 0.659 / 0.014 / 0.562 | 0.999 / 0.022 / 0.586 | 0.001 / 0.004 |
| prevalence shifted to 0.20 | scored | 0.676 / **0.329** / 0.529 | 1.000 / 0.000 / 0.200 | 0.051 / 0.549 |
| prevalence shifted to 0.40 | scored | 0.674 / 0.147 / 0.547 | 1.000 / 0.000 / 0.400 | 0.011 / 0.102 |
| prevalence shifted to 0.70 | scored | 0.676 / 0.125 / 0.575 | 1.000 / 0.000 / 0.700 | 0.008 / 0.071 |

## Findings

1. **No silent failure.** Missing inputs are rejected in strict mode, which is what the API uses. V1 returned a default "no churn" instead. Permissive imputation degrades gracefully (AUC −0.007 to −0.023).
2. **Covariate shifts damage calibration more than ranking.** support_calls +2 leaves AUC nearly unchanged but multiplies ECE by 5 (simulated) and pushes the Kaggle model's mean prediction from 0.57 to 0.79. Score PSI detects these shifts (0.12 / 0.38).
3. **Prevalence (label) shift is invisible to ranking metrics.** On the simulated track AUC stays at 0.676 while ECE rises to 0.33 at 20% prevalence, and score PSI barely moves (0.05) because P(X|y) is unchanged. Detecting it requires labels or prior-shift estimation. Recalibration (e.g. intercept adjustment) is the remedy. The Kaggle model is unaffected only because its in-distribution predictions are near-deterministic.
4. **Robust to outliers and unknown categories:** spend outliers change nothing material, and unknown categories are encoded as all-zero one-hot with a warning.
5. **Data corruption** (shuffling a weak feature) costs 0.017 AUC on the simulated track. Corruption of strong features would need data-quality checks upstream; schema validation alone does not catch it.
