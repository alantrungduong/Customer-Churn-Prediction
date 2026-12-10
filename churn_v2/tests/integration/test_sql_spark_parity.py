"""SQL (DuckDB) and PySpark feature parity with the pandas FeatureEngineer."""
import shutil

import numpy as np
import pytest

from churn_v2 import config
from churn_v2.analysis.sql_analytics import load_queries, parity_with_pandas, run
from churn_v2.data.sources import generate_simulated

pytestmark = pytest.mark.integration


def test_sql_queries_parse_and_run():
    df = generate_simulated(3000, seed=4, days=5)
    q = load_queries()
    assert {"dq_overview", "churn_by_segment", "engineered_features", "monitoring_daily"} <= set(q)
    res = run(df)
    assert int(res["dq_overview"]["duplicate_ids"].iloc[0]) == 0
    assert len(res["monitoring_daily"]) == 5
    assert abs(res["churn_by_segment"]["n"].sum() - len(df)) == 0


def test_sql_feature_parity():
    df = generate_simulated(3000, seed=5)
    par = parity_with_pandas(df)
    assert max(par["max_abs_diff"].values()) < 1e-9
    assert sum(par["categorical_mismatches"].values()) == 0


@pytest.mark.spark
@pytest.mark.skipif(shutil.which("java") is None, reason="Java not available for PySpark")
def test_spark_gold_matches_pandas(tmp_path):
    pyspark = pytest.importorskip("pyspark")
    import sys

    sys.path.insert(0, str(config.PROJECT_ROOT / "spark"))
    from spark_pipeline import gold, silver, spark_session

    from churn_v2.features.engineering import ENGINEERED_NUMERIC, FeatureEngineer

    df = generate_simulated(2000, seed=6)
    raw = df.rename(columns={v: k for k, v in config.KAGGLE_COLUMN_MAP.items()}).drop(columns=["event_date", "p_true"])
    raw["CustomerID"] = np.arange(1, len(raw) + 1, dtype=float)
    raw["Churn"] = raw["Churn"].astype(float)
    raw["Total Spend"] = raw["Total Spend"].clip(upper=1000)
    spark = spark_session(partitions=2)
    try:
        sdf = spark.createDataFrame(raw)
        valid, quarantine = silver(sdf)
        n_quarantined = quarantine.count()
        g = gold(valid).toPandas().sort_values(config.ID_COL)
    finally:
        spark.stop()
    assert n_quarantined == 0  # all simulated rows are inside the documented domains
    ref = raw.rename(columns=config.KAGGLE_COLUMN_MAP)
    fe = FeatureEngineer().fit(ref[config.RAW_FEATURES]).transform(ref[config.RAW_FEATURES])
    fe[config.ID_COL] = ref[config.ID_COL].astype(int).astype(str)
    fe = fe.sort_values(config.ID_COL)
    assert len(g) == len(fe)
    for c in ENGINEERED_NUMERIC:
        np.testing.assert_allclose(g[c].to_numpy(float), fe[c].to_numpy(float), rtol=1e-12, atol=1e-12)
