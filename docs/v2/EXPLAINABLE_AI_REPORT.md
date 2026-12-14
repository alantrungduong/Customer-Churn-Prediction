# Explainable AI Report

- **Code:** `pipelines/post_model.py::stage_explain`.
- **Results:** `<track>/explain_summary.json`, `explain_shap_global.csv`, `explain_permutation_importance.csv`, `explain_lr_coefficients.csv` (simulated), `explain_tree_importance.csv` (Kaggle).
- **Figures:** `docs/v2/figures/shap_summary_<track>.png`, `shap_waterfall_<track>.png`, `pdp_ice_<track>.png`.
- **Execution:** SHAP actually ran on 3,000 validation rows per track (V1 had SHAP configured but never enabled). Explainers: `LinearExplainer` for the simulated track (LR) and `TreeExplainer` for the Kaggle track (XGBoost).

## 1. Global explanations

### Simulated track (known truth: signal = support_calls, contract_length, payment_delay, usage_frequency, tenure)

| Rank | Mean \|SHAP\| (log-odds) | Permutation importance (validation AUC drop ± SD, 5 repeats) |
|---|---|---|
| 1 | support_calls 0.361 | support_calls 0.082 ± 0.006 |
| 2 | contract = Monthly 0.229 | contract_length 0.049 ± 0.005 |
| 3 | payment_delay 0.224 | payment_delay 0.028 ± 0.004 |
| 4 | usage_frequency 0.162 | usage_frequency 0.017 ± 0.004 |
| 5 | contract = Annual 0.142 | tenure_months 0.006 ± 0.002 |
| 6 | tenure_months 0.136 | last_interaction ≈ 0.0001 |
| — | all noise features ≤ 0.019 | gender, subscription, total_spend, age ≈ 0 (within ±SD) |

**LR coefficients** (log-odds per 1 SD; one-hot levels are not dropped):

| Feature | Coefficient | Odds ratio |
|---|---|---|
| contract Monthly | +0.457 | 1.58 |
| contract Annual | −0.431 | 0.65 |
| support_calls | +0.413 | 1.51 |
| payment_delay_days | +0.257 | 1.29 |
| usage_frequency | −0.186 | 0.83 |
| tenure_months | −0.153 | 0.86 |
| noise features | \|coef\| ≤ 0.037 | — |

The signs and ranking match the data-generating formula (`p_true` increases with calls, delay and Monthly contracts, and decreases with usage and tenure). The noise features receive near-zero attributions. **SHAP, permutation importance and the coefficients all recover the true structure.**

### Kaggle track

| Rank | Mean \|SHAP\| (log-odds) | Permutation AUC drop |
|---|---|---|
| 1 | support_calls 5.16 | support_calls 0.108 |
| 2 | total_spend 3.03 | total_spend 0.047 |
| 3 | age 2.88 | age 0.030 |
| 4 | payment_delay 2.10 | payment_delay 0.023 |
| 5 | contract = Monthly 1.96 | contract_length 0.021 |
| 6 | last_interaction 1.76 | last_interaction 0.008 |
| 7 | gender = Female 1.42 | gender 0.008 |

These are exactly the variables in the deterministic labelling rules found during EDA (support calls > 5, spend < 500, age > 50, delay > 20, Monthly). Large log-odds attributions reflect near-certain predictions.

## 2. Local explanations

`shap_waterfall_<track>.png` decomposes the highest-risk validation customer's prediction into per-feature contributions from the base rate. The customer's features and predicted probability are stored in `explain_summary.json["local_example"]`.

## 3. Partial dependence / ICE

`pdp_ice_<track>.png` shows PDP (average) and 60 ICE curves for the top three numeric features. Simulated: monotone increasing in support_calls and payment_delay, decreasing in usage, with near-parallel ICE curves. This is consistent with an additive model without interactions. Kaggle: step functions at the rule thresholds (e.g. a jump at support_calls = 6).

## 4. Limitations

- **Association, not causation.** For example, SHAP says the model uses support_calls; it does not say that reducing calls would prevent churn.
- **SHAP for one-hot features** is reported per level. Summing the levels gives the attribution of the original variable.
- **PDP assumes feature independence.** That holds on the simulated data by construction, but would not in real data with correlated features.
- **Permutation importance** is computed on 3,000 validation rows with 5 repeats. Differences below about 2 SD are not meaningful.
- **Kaggle explanations describe a synthetic labelling rule**, not customer behaviour.
