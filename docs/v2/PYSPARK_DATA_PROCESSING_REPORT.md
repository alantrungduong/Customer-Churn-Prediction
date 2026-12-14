# PySpark Data Processing Report

- **Code:** `churn_v2/spark/spark_pipeline.py`.
- **Results:** `docs/v2/results/spark_pipeline_results.json`.
- **Test:** `churn_v2/tests/integration/test_sql_spark_parity.py::test_spark_gold_matches_pandas` (passes).

## 1. What the pipeline does

| Layer | Spark implementation |
|---|---|
| Bronze | `spark.read.csv` with an **explicit `StructType` schema**, `mode=PERMISSIVE` (type errors become nulls and are caught by validation) |
| Silver | Mapping to the canonical schema; drop fully-empty rows; domain/category/target validation with a **quarantine** dataframe; id cast; `dropDuplicates(customer_id)` |
| Gold | Same 7 numeric + 2 binned engineered features as `FeatureEngineer`; **window features** `percent_rank` and deviation from the contract-type mean (`Window.partitionBy("contract_length")`); `repartition(8, "contract_length")` |
| Aggregates | Churn rate by contract × subscription |
| Data quality | Raw/valid/quarantined counts, distinct ids, null cells |

The window features are descriptive only and deliberately **not used for modelling**. A cohort statistic computed over all rows would leak information across train/test splits.

## 2. Results (measured)

| Dataset | Raw rows | Valid | Quarantined | Distinct ids | Null cells | Parity with pandas |
|---|---|---|---|---|---|---|
| kaggle_train | 440,833 | 440,832 (1 fully-empty row dropped, same rule as pandas) | 0 | 440,832 | 0 | same ids ✔; max abs diff on numeric + engineered features **8.9e-16** (floating-point rounding); categorical mismatches 0; target mismatches 0 |
| kaggle_test | 64,374 | 64,374 | 0 | 64,374 | 0 | same ✔; max abs diff 8.9e-16; 0 mismatches |

## 3. Runtime (honest benchmark)

| Dataset | Spark local[4], end-to-end including `toPandas` | pandas equivalent (load + features + aggregate) |
|---|---|---|
| kaggle_train (440k rows) | 27.95 s | 1.00 s |
| kaggle_test (64k rows) | 5.96 s | 0.14 s |

- **Hardware:** AMD Ryzen 5 5500U (6C/12T), 23.3 GB RAM, Windows 11, Spark 3.5.4, Java 17.
- **Load:** measured while another experiment process was using about 6 threads, so the absolute times are indicative.

**Conclusion.** At this size Spark is 20–40× slower than pandas, because of JVM start-up, Python↔JVM serialization and shuffle overhead. The pandas pipeline therefore remains the production path. The Spark implementation shows the same Bronze/Silver/Gold logic in a form that scales horizontally, and its output is verified equal to pandas.

## 4. Limitations

- Local mode only. No cluster, and no Iceberg catalog integration: the Nessie/MinIO stack was not running. Writing Iceberg tables from Spark would need the `iceberg-spark-runtime` JAR and catalog configuration. This is not executed.
- Outputs are written via pyarrow after `toPandas`, because Hadoop native binaries (winutils) are unavailable on Windows.
