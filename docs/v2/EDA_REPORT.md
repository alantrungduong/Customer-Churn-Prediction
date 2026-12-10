# EDA Report

**Scope.** Training splits only: Kaggle 264,499 rows; simulated 60,000 rows. The external Kaggle testing file is used only for a descriptive, label-free comparison of distributions. Code: `churn_v2/src/churn_v2/analysis/statistics.py` and `pipelines/run_eda.py`. Notebook: `churn_v2/notebooks/01_advanced_eda.ipynb`. Tables: `docs/v2/results/eda/`. Figures: `docs/v2/figures/eda_*.png`.

## 1. Univariate (Kaggle training split)

| Feature | Mean | SD | Min | Median | Max | Skew | Excess kurtosis | Unique |
|---|---|---|---|---|---|---|---|---|
| age | 39.35 | 12.43 | 18 | 39 | 65 | 0.17 | −0.86 | 48 |
| tenure_months | 31.28 | 17.24 | 1 | 32 | 60 | −0.06 | −1.19 | 60 |
| usage_frequency | 15.81 | 8.59 | 1 | 16 | 30 | −0.04 | −1.18 | 30 |
| support_calls | 3.61 | 3.07 | 0 | 3 | 10 | 0.67 | −0.75 | 11 |
| payment_delay_days | 12.96 | 8.26 | 0 | 12 | 30 | 0.27 | −0.90 | 31 |
| total_spend | 631.57 | 240.86 | 100 | 660.54 | 1000 | −0.46 | −0.75 | 59,265 |
| last_interaction_days | 14.47 | 8.60 | 1 | 14 | 30 | 0.18 | −1.15 | 30 |

- All numeric features are bounded, with near-uniform shapes (negative excess kurtosis) and mild skew. A log transform is not needed for modelling. `log_total_spend` is still offered as an engineered feature and evaluated in the ablation.
- No missing values and no outliers, by either the IQR rule or the robust MAD z-score > 3.5.
- Categorical shares: Male 56.7% / Female 43.3%; subscription about 1/3 each; contract Annual 40.3%, Quarterly 39.9%, Monthly 19.8%.
- Target prevalence: 56.7%, so the data is balanced enough that resampling is not a priority (see `CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md`).

## 2. Bivariate — churn rate by segment (95% Wilson CI)

| Segment | Churn rate |
|---|---|
| contract Monthly | **1.000** [0.9999, 1.000] |
| contract Annual / Quarterly | 0.460 / 0.460 |
| support_calls 0–2 / 3–5 / 6–10 | 0.307 / 0.585 / **1.000** |
| payment_delay 0–20 / 21–30 | 0.466 / **1.000** |
| age 18–30 / 31–45 / 46–60 / 61+ | 0.549 / 0.439 / 0.676 / **1.000** |
| gender Female / Male | 0.665 / 0.492 |
| subscription Basic / Premium / Standard | 0.582 / 0.559 / 0.561 |

Several segments churn at exactly 100%. The rule-purity table shows that the union of four simple rules covers 51.1% of rows with 100% churn, while the remaining rows churn at 11.4%. This pattern indicates synthetic, rule-based labelling. It explains why tree models reach in-distribution AUC ≈ 1.0 and why accuracy on this file says little about real-world performance.

## 3. Correlation and association

- **Spearman correlation with churn:** support_calls 0.558, total_spend −0.397, payment_delay 0.287, age 0.194, last_interaction 0.149, tenure −0.050, usage −0.046.
- **Between numeric features:** all |ρ| < 0.1 (heatmap `figures/eda_correlation_kaggle.png`), so multicollinearity is not a concern and the correlation filter is expected to remove nothing among raw features.
- **Categorical–categorical Cramér's V:** ≤ 0.067 (gender × contract). The categorical features are practically independent.

## 4. Multivariate / interactions

- The rule structure is interaction-free: each rule alone yields 100% churn. Outside the rules, churn is low and depends weakly on the remaining features. A linear model on raw features cannot represent hard thresholds, which explains its lower in-distribution AUC on this track (see the model reports). Trees represent them exactly.
- The engineered interaction `calls_x_delay` and the ratios are evaluated in the ablation instead of being assumed useful.

## 5. Partition comparison (training split vs external Kaggle testing file, labels not used)

| Feature | KS / Cramér's V | PSI |
|---|---|---|
| support_calls | 0.293 | **0.381** |
| payment_delay_days | 0.240 | **0.272** |
| total_spend | 0.202 | 0.161 |
| contract_length | 0.138 | 0.109 |
| age | 0.147 | 0.105 |
| others | ≤ 0.08 | < 0.05 |

The external file is materially shifted, so external results should be read as a robustness test, not as an estimate of in-distribution performance. Train vs validation: maximum PSI 0.0002, as expected from a correct random split.

## 6. Simulated track — sanity check of the EDA itself

On simulated data, where the true signal set is known, univariate analysis recovers the design: the signal features show differences (see `STATISTICAL_ANALYSIS_REPORT.md`) and the noise features do not. This validates the EDA/statistics code on data with known answers.

## 7. Decisions taken from EDA (training data only)

1. No outlier capping or removal (none detected).
2. One-hot encoding for categoricals. Ordinal encoding is available only with business order.
3. Standard scaling for linear models only.
4. Do not use resampling by default (prevalence 56–57%). Study it separately, including a controlled low-prevalence experiment.
5. Treat the Kaggle in-distribution results as optimistic, and make the external shifted file and the simulated track the primary evidence for generalisation, calibration and stability claims.
