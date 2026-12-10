# SQL Analytics Report

- **Queries:** `churn_v2/sql/queries.sql`.
- **Runner:** `churn_v2.analysis.sql_analytics`.
- **Outputs:** `docs/v2/results/sql/`.
- **Engine actually executed:** DuckDB 1.1.3, local and in-process.
- **Trino status:** the queries are written in ANSI SQL for Trino over `iceberg.gold.churn_features`. They were **not executed on Trino** in this project because the Docker stack was not running on the development machine (TDL-008).

## Query catalogue

| Query | SQL techniques | Purpose | Result (Kaggle training split, 264,499 rows) |
|---|---|---|---|
| `dq_overview` | conditional aggregation | Data-quality counts | 0 duplicate ids, 0 key nulls, 0 domain violations, 0 invalid targets |
| `duplicate_feature_rows` | CTE + `ROW_NUMBER() OVER (PARTITION BY …)` | Exact-duplicate detection | 0 duplicate rows |
| `churn_by_segment` | CTE, `GROUP BY`, CI arithmetic, `SUM() OVER ()` | Churn by contract × subscription with 95% CI and share of churners | Monthly × {Basic, Standard, Premium} = 1.000; other cells 0.45–0.48 |
| `support_calls_deciles` | `NTILE(10) OVER (ORDER BY …)` | Feature distribution vs churn | monotone increase, top deciles at 1.000 |
| `spend_rank_within_contract` | `PERCENT_RANK() OVER (PARTITION BY … ORDER BY …)` | Within-group ranking | see CSV |
| `engineered_features` | `GREATEST`, `LN`, `CASE` | Feature extraction in SQL | **parity with pandas: max abs diff 0.0 on all 7 numeric features, 0 categorical mismatches** (264,499 rows and 150,000 stream rows; `sql_pandas_parity.json`) |
| `monitoring_daily` | CTE, `LAG() OVER`, rolling `AVG() OVER (ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)` | Daily monitoring over a dated log | simulated stream: mean support calls 4.96 (day 1) → 7.44 (day 30); churn rate 0.564 → 0.748 (injected drift) |

## Notes and limitations

- Every query reads a logical table `customers`. On Trino, the queries would read the Gold Iceberg table, whose column names match the canonical schema written by `lakehouse_etl_dag.silver_to_gold`.
- Engine differences to watch when porting: `LN`, `GREATEST` and `PERCENT_RANK` exist in both DuckDB and Trino. Integer division semantics differ between engines, which is why the queries multiply by `1.0` before averaging.
- `monitoring_daily` was run on the **simulated** stream (dates are simulated). There is no real production log with ground truth.
