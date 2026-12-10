-- churn_v2 analytical SQL.
-- Written in ANSI SQL (CTEs, window functions, CASE, NTILE) so the same queries
-- run on DuckDB locally and on Trino over the Iceberg Gold table with only the
-- table name changed. Engine-specific functions are avoided; where an
-- aggregate differs it is noted inline.
-- Each query is delimited by a "-- name: <query_name>" header and reads from
-- the logical table `customers` (registered by churn_v2/sql/run_sql.py).

-- name: dq_overview
-- Data quality: row counts, nulls, domain violations and duplicate ids.
SELECT
    COUNT(*)                                                        AS n_rows,
    COUNT(DISTINCT customer_id)                                     AS n_distinct_ids,
    COUNT(*) - COUNT(DISTINCT customer_id)                          AS duplicate_ids,
    SUM(CASE WHEN age IS NULL OR tenure_months IS NULL OR total_spend IS NULL THEN 1 ELSE 0 END) AS rows_with_key_nulls,
    SUM(CASE WHEN age NOT BETWEEN 18 AND 100 THEN 1 ELSE 0 END)     AS age_out_of_domain,
    SUM(CASE WHEN total_spend < 0 THEN 1 ELSE 0 END)                AS negative_spend,
    SUM(CASE WHEN contract_length NOT IN ('Monthly', 'Quarterly', 'Annual') THEN 1 ELSE 0 END) AS invalid_contract,
    SUM(CASE WHEN churned NOT IN (0, 1) THEN 1 ELSE 0 END)          AS invalid_target
FROM customers;

-- name: duplicate_feature_rows
-- Exact duplicates on all features + target (window-function based).
WITH ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY age, gender, tenure_months, usage_frequency, support_calls,
                            payment_delay_days, subscription_type, contract_length,
                            total_spend, last_interaction_days, churned
               ORDER BY customer_id) AS rn
    FROM customers
)
SELECT COUNT(*) AS duplicate_rows FROM ranked WHERE rn > 1;

-- name: churn_by_segment
-- Churn rate by contract x subscription with a normal-approximation 95% CI
-- and each segment's share of all churners (window over the whole result).
WITH seg AS (
    SELECT contract_length, subscription_type,
           COUNT(*)            AS n,
           SUM(churned)        AS churners,
           AVG(churned * 1.0)  AS churn_rate
    FROM customers
    GROUP BY contract_length, subscription_type
)
SELECT contract_length, subscription_type, n, churners,
       ROUND(churn_rate, 4)                                               AS churn_rate,
       ROUND(churn_rate - 1.96 * SQRT(churn_rate * (1 - churn_rate) / n), 4) AS ci_low,
       ROUND(churn_rate + 1.96 * SQRT(churn_rate * (1 - churn_rate) / n), 4) AS ci_high,
       ROUND(churners * 1.0 / SUM(churners) OVER (), 4)                  AS share_of_all_churners
FROM seg
ORDER BY churn_rate DESC;

-- name: support_calls_deciles
-- Feature distribution: NTILE deciles of support_calls with churn rate per decile.
WITH d AS (
    SELECT support_calls, churned, NTILE(10) OVER (ORDER BY support_calls, customer_id) AS decile
    FROM customers
)
SELECT decile, MIN(support_calls) AS min_calls, MAX(support_calls) AS max_calls,
       COUNT(*) AS n, ROUND(AVG(churned * 1.0), 4) AS churn_rate
FROM d GROUP BY decile ORDER BY decile;

-- name: spend_rank_within_contract
-- Window functions: rank and percentile of spend within each contract type,
-- and churn rate of the top spend quartile per contract.
WITH r AS (
    SELECT customer_id, contract_length, total_spend, churned,
           PERCENT_RANK() OVER (PARTITION BY contract_length ORDER BY total_spend) AS spend_pct_rank
    FROM customers
)
SELECT contract_length,
       CASE WHEN spend_pct_rank >= 0.75 THEN 'top_quartile' ELSE 'rest' END AS spend_band,
       COUNT(*) AS n, ROUND(AVG(churned * 1.0), 4) AS churn_rate
FROM r GROUP BY 1, 2 ORDER BY 1, 2;

-- name: engineered_features
-- Feature extraction in SQL, mirroring churn_v2.features.engineering.FeatureEngineer
-- (used to test SQL / pandas parity).
SELECT customer_id,
       tenure_months / GREATEST(age, 1.0)                         AS tenure_age_ratio,
       total_spend / GREATEST(usage_frequency, 1.0)               AS spend_per_usage,
       support_calls / GREATEST(tenure_months, 1.0)               AS support_calls_per_tenure,
       total_spend / GREATEST(tenure_months, 1.0)                 AS avg_monthly_spend,
       LN(1 + GREATEST(total_spend, 0.0))                         AS log_total_spend,
       support_calls * payment_delay_days                         AS calls_x_delay,
       usage_frequency / GREATEST(last_interaction_days, 1.0)     AS engagement_recency,
       CASE WHEN tenure_months <= 12 THEN 'lt1y' WHEN tenure_months <= 24 THEN '1to2y'
            WHEN tenure_months <= 36 THEN '2to3y' ELSE '3yplus' END AS tenure_group,
       CASE WHEN total_spend <= 300 THEN 'lt300' WHEN total_spend <= 600 THEN '300to600'
            WHEN total_spend <= 900 THEN '600to900' ELSE '900plus' END AS spend_group
FROM customers;

-- name: monitoring_daily
-- Monitoring query over a prediction/event log with a date column: daily volume,
-- churn rate, mean feature values and day-over-day change (LAG window).
WITH daily AS (
    SELECT CAST(event_date AS DATE) AS day,
           COUNT(*) AS n,
           AVG(churned * 1.0) AS churn_rate,
           AVG(support_calls) AS mean_support_calls,
           AVG(payment_delay_days) AS mean_payment_delay
    FROM customers
    GROUP BY 1
)
SELECT day, n, ROUND(churn_rate, 4) AS churn_rate,
       ROUND(mean_support_calls, 3) AS mean_support_calls,
       ROUND(mean_support_calls - LAG(mean_support_calls) OVER (ORDER BY day), 3) AS dod_change_support_calls,
       ROUND(AVG(mean_support_calls) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 3) AS rolling7_support_calls,
       ROUND(mean_payment_delay, 3) AS mean_payment_delay
FROM daily ORDER BY day;
