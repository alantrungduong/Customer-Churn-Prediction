# Statistical Analysis Report

Code: `churn_v2.analysis.statistics`. Notebook: `churn_v2/notebooks/02_statistical_analysis.ipynb`. Tables: `docs/v2/results/eda/{kaggle,simulated}__*.csv`.

## 1. Method choices and assumptions

| Question | Method | Why | Assumptions / caveats |
|---|---|---|---|
| Do numeric features differ between churners and non-churners? | **Mann–Whitney U** (primary), rank-biserial correlation as effect size | Bounded, non-normal integer features; rank test needs no normality | Independent observations (one row per customer). Tests stochastic dominance, not means |
| Same, mean view | Welch's t-test, Cohen's d | Unequal variances between groups | Normality is not met, but n is large (CLT), so it is reported as secondary |
| Are categorical features associated with churn? | χ² test of independence, **Cramér's V** | Standard for contingency tables | All expected counts ≥ 5 (minimum is in the thousands) |
| Non-linear dependence | Mutual information (nats) on a 50k sample | Captures non-monotone relationships | The kNN estimator is biased upward for continuous features with small true MI (see §4) |
| Multiple testing | Holm (FWER) and Benjamini–Hochberg (FDR) | Applied within two families per dataset: 7 numeric tests and 3 categorical tests (pooling all 10 does not change any decision) | — |
| Rates | Wilson 95% CI | Correct coverage near 0/1 (many segments are at 100%) | — |

**Significance vs practical significance.** With n = 264,499, p-values are essentially 0 for every Kaggle feature. Conclusions are therefore based on effect sizes: |rank-biserial| < 0.1 negligible, < 0.3 small, < 0.5 medium, else large; Cramér's V uses the same cut-offs.

## 2. Kaggle training split (n = 264,499)

| Feature | Mean churn / no churn | Rank-biserial | Cohen's d | Holm p | Effect |
|---|---|---|---|---|---|
| support_calls | 5.15 / 1.59 | 0.645 | 1.41 | < 1e-300 | **large** |
| total_spend | 541.4 / 749.6 | −0.463 | −0.96 | ≈ 0 | medium |
| payment_delay_days | 15.20 / 10.02 | 0.334 | 0.66 | ≈ 0 | medium |
| age | 41.71 / 36.27 | 0.226 | 0.45 | ≈ 0 | small |
| last_interaction_days | 15.59 / 13.00 | 0.173 | 0.31 | ≈ 0 | small |
| tenure_months | 30.52 / 32.27 | −0.058 | −0.10 | ≈ 0 | negligible |
| usage_frequency | 15.47 / 16.26 | −0.053 | −0.09 | ≈ 0 | negligible |

| Categorical | Cramér's V | Effect |
|---|---|---|
| contract_length | 0.435 | medium |
| gender | 0.173 | small |
| subscription_type | 0.021 | negligible (yet "significant", p ≈ 0) |

Mutual information ranking: total_spend 0.419, support_calls 0.246, age 0.130, contract_length 0.128, payment_delay 0.126, gender 0.015, last_interaction 0.015, usage 0.002, tenure 0.0002, subscription 0.0002.

`subscription_type`, `tenure_months` and `usage_frequency` are **statistically significant but practically negligible**. This is a concrete example of why p-values alone are not used for feature decisions.

## 3. Simulated training split (n = 60,000) — test of the method against known truth

| Feature | True role | Rank-biserial | Holm p | BH p | Decision at α = 0.05 (Holm) |
|---|---|---|---|---|---|
| support_calls | signal | 0.221 | ≈ 0 | ≈ 0 | significant ✔ |
| payment_delay_days | signal | 0.136 | ≈ 0 | ≈ 0 | significant ✔ |
| usage_frequency | signal | −0.098 | ≈ 0 | ≈ 0 | significant ✔ |
| tenure_months | signal | −0.078 | ≈ 0 | ≈ 0 | significant ✔ |
| age | noise | −0.009 | 0.157 | 0.073 | not significant ✔ |
| total_spend | noise | 0.006 | 0.435 | 0.253 | not significant ✔ |
| last_interaction_days | noise | 0.005 | 0.435 | 0.322 | not significant ✔ |
| contract_length (χ²) | signal | V = 0.160 | ≈ 0 | — | significant ✔ |
| gender (χ²) | noise | V = 0.002 | 1.0 | — | not significant ✔ |
| subscription_type (χ²) | noise | V = 0.003 | 1.0 | — | not significant ✔ |

All 10 decisions match the known data-generating process: 0 false positives and 0 false negatives after Holm correction. The raw (unadjusted) p-value for age is 0.052, which is close to the 0.05 threshold. This shows why correction matters when many tests are run.

## 4. A documented estimator pitfall

Mutual information gives `age` (a pure noise feature on simulated data) MI = 0.0059 nats, above the true signal feature `usage_frequency` (0.0040). `age` has 53 levels and is treated as continuous by the kNN MI estimator, which has positive small-sample bias. Rank tests with multiple-testing correction did not make this mistake. MI-based selection is therefore compared against other selectors and assessed for stability, not trusted alone (`FEATURE_SELECTION_REPORT.md`).

## 5. Limitations

- Observational associations only; nothing here is causal.
- Tests assume independent rows, which holds by construction (one row per customer).
- Kaggle results describe a synthetic, rule-labelled file. The effect sizes describe the generator's rules, not customer behaviour.
