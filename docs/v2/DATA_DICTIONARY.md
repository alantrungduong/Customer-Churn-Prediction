# Data Dictionary — canonical schema (`churn_v2.config`)

| Canonical name | Kaggle column | Type | Valid domain (validation rule) | Observed range (Kaggle train split) | Description |
|---|---|---|---|---|---|
| customer_id | CustomerID | string | unique within a dataset | — | Customer identifier (not comparable across Kaggle files) |
| age | Age | float (integer-valued) | 18–100 | 18–65 | Customer age in years |
| gender | Gender | category | {Female, Male} | Male 56.7%, Female 43.3% | Self-reported gender (protected attribute; used for fairness diagnostics) |
| tenure_months | Tenure | float (integer-valued) | 0–120 | 1–60 | Months as a customer |
| usage_frequency | Usage Frequency | float (integer-valued) | 0–31 | 1–30 | Usage events per month (units undocumented) |
| support_calls | Support Calls | float (integer-valued) | 0–50 | 0–10 | Support calls (period undocumented) |
| payment_delay_days | Payment Delay | float (integer-valued) | 0–90 | 0–30 | Days of payment delay |
| subscription_type | Subscription Type | category (ordered) | {Basic, Standard, Premium} | ~1/3 each | Plan tier |
| contract_length | Contract Length | category (ordered) | {Monthly, Quarterly, Annual} | Annual 40.3%, Quarterly 39.9%, Monthly 19.8% | Contract duration |
| total_spend | Total Spend | float | 0–100,000 | 100–1,000 (simulator: up to 1,200) | Total spend (currency undocumented) |
| last_interaction_days | Last Interaction | float (integer-valued) | 0–365 | 1–30 | Days since last interaction |
| churned | Churn | int {0,1} | {0,1} | prevalence 0.5671 | 1 = churned (definition and timing undocumented in source) |
| p_true | — | float | [0.05, 0.95] | simulated data only | True churn probability used by the simulator |
| event_date | — | date | — | simulated stream only | Simulated day (not a real timestamp) |

## Engineered features (`churn_v2.features.engineering.FeatureEngineer`, row-wise, no fitted state)

| Feature | Formula |
|---|---|
| tenure_age_ratio | tenure_months / max(age, 1) |
| spend_per_usage | total_spend / max(usage_frequency, 1) |
| support_calls_per_tenure | support_calls / max(tenure_months, 1) |
| avg_monthly_spend | total_spend / max(tenure_months, 1) |
| log_total_spend | ln(1 + max(total_spend, 0)) |
| calls_x_delay | support_calls × payment_delay_days |
| engagement_recency | usage_frequency / max(last_interaction_days, 1) |
| tenure_group | fixed edges (0,12], (12,24], (24,36], >36 → lt1y / 1to2y / 2to3y / 3yplus |
| spend_group | fixed edges ≤300, ≤600, ≤900, >900 → lt300 / 300to600 / 600to900 / 900plus |

The same features are implemented in SQL (`churn_v2/sql/queries.sql::engineered_features`) and in PySpark (`churn_v2/spark/spark_pipeline.py::gold`). Parity with pandas is tested.
