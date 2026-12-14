"""Run the project's analytical SQL (churn_v2/sql/queries.sql) with DuckDB.

DuckDB is used as a local SQL engine because the Trino container stack is not
running in the development environment. The queries are ANSI SQL and are
intended to run on Trino against ``iceberg.gold.churn_features`` unchanged
except for the table name (not executed on Trino in this project - see
docs/v2/SQL_ANALYTICS_REPORT.md).
"""
from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd

from churn_v2 import config

SQL_FILE = config.PROJECT_ROOT / "sql" / "queries.sql"


def load_queries(path: Path = SQL_FILE) -> dict[str, str]:
    text = path.read_text()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def run(df: pd.DataFrame, names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    con = duckdb.connect()
    con.register("customers", df)
    q = load_queries()
    out = {}
    for name, sql in q.items():
        if names and name not in names:
            continue
        if name == "monitoring_daily" and "event_date" not in df.columns:
            continue
        out[name] = con.execute(sql).df()
    con.close()
    return out


def parity_with_pandas(df: pd.DataFrame) -> dict:
    """Max absolute difference between SQL and pandas engineered features."""
    from churn_v2.features.engineering import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, FeatureEngineer

    sql = run(df, ["engineered_features"])["engineered_features"].set_index(config.ID_COL)
    pdf = FeatureEngineer().fit(df[config.RAW_FEATURES]).transform(df[config.RAW_FEATURES])
    pdf.index = df[config.ID_COL].to_numpy()
    sql = sql.loc[pdf.index]
    num_diff = {c: float((sql[c].astype(float) - pdf[c].astype(float)).abs().max()) for c in ENGINEERED_NUMERIC}
    cat_mismatch = {c: int((sql[c].astype(str) != pdf[c].astype(str)).sum()) for c in ENGINEERED_CATEGORICAL}
    return {"n_rows": int(len(df)), "max_abs_diff": num_diff, "categorical_mismatches": cat_mismatch}
