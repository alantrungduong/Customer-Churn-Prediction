"""PySpark data-processing pipeline for the raw Kaggle files.

Purpose: show a Spark implementation of the Bronze -> Silver -> Gold logic
(schema enforcement, cleansing with quarantine, canonical schema, engineered
features, window features, segment aggregation, data-quality checks,
partitioned processing) and verify it produces the same output as the pandas
pipeline (`churn_v2.data.sources.load_kaggle` + `FeatureEngineer`).

Spark is not needed for this data size (~0.5M rows); the benchmark in
docs/v2/PYSPARK_DATA_PROCESSING_REPORT.md reports the measured overhead
honestly. Outputs are collected with ``toPandas`` and written with pyarrow
because native Hadoop binaries (winutils) are unavailable on the Windows
development machine.

Usage: python churn_v2/spark/spark_pipeline.py
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from churn_v2 import config
from churn_v2.data.sources import locate_kaggle_dir

RAW_SCHEMA = T.StructType(
    [
        T.StructField("CustomerID", T.DoubleType()),
        T.StructField("Age", T.DoubleType()),
        T.StructField("Gender", T.StringType()),
        T.StructField("Tenure", T.DoubleType()),
        T.StructField("Usage Frequency", T.DoubleType()),
        T.StructField("Support Calls", T.DoubleType()),
        T.StructField("Payment Delay", T.DoubleType()),
        T.StructField("Subscription Type", T.StringType()),
        T.StructField("Contract Length", T.StringType()),
        T.StructField("Total Spend", T.DoubleType()),
        T.StructField("Last Interaction", T.DoubleType()),
        T.StructField("Churn", T.DoubleType()),
    ]
)


def spark_session(partitions: int = 8) -> SparkSession:
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    return (
        SparkSession.builder.master("local[4]")
        .appName("churn_v2_spark")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", str(partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def bronze(spark: SparkSession, path: str) -> DataFrame:
    # mode=PERMISSIVE + explicit schema: type mismatches become nulls and are quarantined below
    return spark.read.csv(path, header=True, schema=RAW_SCHEMA, mode="PERMISSIVE")


def silver(df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Canonical schema + validation. Returns (valid, quarantine)."""
    mapped = df.select([F.col(f"`{k}`").alias(v) for k, v in config.KAGGLE_COLUMN_MAP.items()])
    all_null = F.lit(True)
    for c in mapped.columns:
        all_null = all_null & F.col(c).isNull()
    mapped = mapped.filter(~all_null)  # same rule as pandas loader (drop fully-empty rows)
    checks = []
    for c, (lo, hi) in config.NUMERIC_DOMAINS.items():
        checks.append(F.col(c).isNull() | (F.col(c) < lo) | (F.col(c) > hi))
    for c, levels in config.CATEGORY_DOMAINS.items():
        checks.append(F.col(c).isNull() | (~F.col(c).isin(levels)))
    checks.append(F.col(config.TARGET).isNull() | (~F.col(config.TARGET).isin([0.0, 1.0])))
    bad = checks[0]
    for c in checks[1:]:
        bad = bad | c
    flagged = mapped.withColumn("_invalid", bad)
    valid = (
        flagged.filter(~F.col("_invalid"))
        .drop("_invalid")
        .withColumn(config.ID_COL, F.col(config.ID_COL).cast("long").cast("string"))
        .withColumn(config.TARGET, F.col(config.TARGET).cast("int"))
        .dropDuplicates([config.ID_COL])
    )
    quarantine = flagged.filter(F.col("_invalid")).drop("_invalid")
    return valid, quarantine


def gold(df: DataFrame) -> DataFrame:
    """Engineered features identical to churn_v2.features.engineering.FeatureEngineer,
    plus window-based features that need cross-row context."""
    g = (
        df.withColumn("tenure_age_ratio", F.col("tenure_months") / F.greatest(F.col("age"), F.lit(1.0)))
        .withColumn("spend_per_usage", F.col("total_spend") / F.greatest(F.col("usage_frequency"), F.lit(1.0)))
        .withColumn("support_calls_per_tenure", F.col("support_calls") / F.greatest(F.col("tenure_months"), F.lit(1.0)))
        .withColumn("avg_monthly_spend", F.col("total_spend") / F.greatest(F.col("tenure_months"), F.lit(1.0)))
        .withColumn("log_total_spend", F.log1p(F.greatest(F.col("total_spend"), F.lit(0.0))))
        .withColumn("calls_x_delay", F.col("support_calls") * F.col("payment_delay_days"))
        .withColumn("engagement_recency", F.col("usage_frequency") / F.greatest(F.col("last_interaction_days"), F.lit(1.0)))
        .withColumn(
            "tenure_group",
            F.when(F.col("tenure_months") <= 12, "lt1y").when(F.col("tenure_months") <= 24, "1to2y").when(F.col("tenure_months") <= 36, "2to3y").otherwise("3yplus"),
        )
        .withColumn(
            "spend_group",
            F.when(F.col("total_spend") <= 300, "lt300").when(F.col("total_spend") <= 600, "300to600").when(F.col("total_spend") <= 900, "600to900").otherwise("900plus"),
        )
    )
    # Window features (descriptive; NOT used for modelling because a cohort
    # statistic computed over all rows would leak across train/test splits).
    w = Window.partitionBy("contract_length")
    g = g.withColumn("spend_pct_rank_in_contract", F.percent_rank().over(w.orderBy("total_spend"))).withColumn(
        "spend_vs_contract_mean", F.col("total_spend") - F.avg("total_spend").over(w)
    )
    return g.repartition(8, "contract_length")  # partitioned processing by a low-cardinality key


def segment_aggregates(df: DataFrame) -> DataFrame:
    return (
        df.groupBy("contract_length", "subscription_type")
        .agg(F.count("*").alias("n"), F.sum(config.TARGET).alias("churners"), F.avg(config.TARGET).alias("churn_rate"))
        .orderBy(F.desc("churn_rate"))
    )


def dq_report(raw: DataFrame, valid: DataFrame, quarantine: DataFrame) -> dict:
    return {
        "raw_rows": raw.count(),
        "valid_rows": valid.count(),
        "quarantined_rows": quarantine.count(),
        "distinct_ids_valid": valid.select(config.ID_COL).distinct().count(),
        "null_cells_valid": int(sum(valid.filter(F.col(c).isNull()).count() for c in config.RAW_FEATURES)),
    }


def compare_with_pandas(gold_pdf, name: str) -> dict:
    import numpy as np

    from churn_v2.data.sources import load_kaggle
    from churn_v2.features.engineering import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, FeatureEngineer

    ref = load_kaggle(name)
    fe = FeatureEngineer().fit(ref[config.RAW_FEATURES]).transform(ref[config.RAW_FEATURES])
    fe[config.ID_COL] = ref[config.ID_COL].to_numpy()
    fe[config.TARGET] = ref[config.TARGET].to_numpy()
    a = fe.set_index(config.ID_COL).sort_index()
    b = gold_pdf.set_index(config.ID_COL).sort_index()
    same_ids = a.index.equals(b.index)
    cols_num = config.NUMERIC_FEATURES + ENGINEERED_NUMERIC
    max_diff = {c: float(np.nanmax(np.abs(a[c].to_numpy(float) - b.loc[a.index, c].to_numpy(float)))) for c in cols_num}
    cat_mism = {c: int((a[c].astype(str) != b.loc[a.index, c].astype(str)).sum()) for c in config.CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL}
    tgt_mism = int((a[config.TARGET] != b.loc[a.index, config.TARGET]).sum())
    return {"rows_pandas": int(len(a)), "rows_spark": int(len(b)), "same_ids": bool(same_ids), "max_abs_diff_numeric": max_diff, "categorical_mismatches": cat_mism, "target_mismatches": tgt_mism}


def benchmark_pandas(name: str) -> float:
    from churn_v2.data.sources import load_kaggle
    from churn_v2.features.engineering import FeatureEngineer

    t0 = time.perf_counter()
    ref = load_kaggle(name, verify_checksum=False)
    FeatureEngineer().fit(ref[config.RAW_FEATURES]).transform(ref[config.RAW_FEATURES])
    ref.groupby(["contract_length", "subscription_type"])[config.TARGET].agg(["count", "sum", "mean"])
    return time.perf_counter() - t0


def main():
    kdir = locate_kaggle_dir()
    spark = spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    results = {"hardware": {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(), "spark_master": "local[4]", "spark_version": spark.version}, "datasets": {}}
    for name, fname in config.KAGGLE_FILES.items():
        t0 = time.perf_counter()
        raw = bronze(spark, str(kdir / fname))
        valid, quarantine = silver(raw)
        g = gold(valid)
        gpdf = g.toPandas()
        seg = segment_aggregates(valid).toPandas()
        spark_s = time.perf_counter() - t0
        dq = dq_report(raw, valid, quarantine)
        parity = compare_with_pandas(gpdf, name)
        pandas_s = benchmark_pandas(name)
        out_dir = config.DATA_DIR / "spark_gold"
        out_dir.mkdir(parents=True, exist_ok=True)
        gpdf.to_parquet(out_dir / f"{name}_gold.parquet", index=False)
        results["datasets"][name] = {
            "dq": dq,
            "parity_with_pandas": parity,
            "segment_aggregates": seg.round(4).to_dict(orient="records"),
            "runtime_seconds": {"spark_end_to_end_incl_toPandas": round(spark_s, 2), "pandas_equivalent": round(pandas_s, 2)},
            "gold_partitions": g.rdd.getNumPartitions(),
        }
        print(name, json.dumps(results["datasets"][name]["dq"]), results["datasets"][name]["runtime_seconds"], flush=True)
    spark.stop()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "spark_pipeline_results.json").write_text(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    main()
