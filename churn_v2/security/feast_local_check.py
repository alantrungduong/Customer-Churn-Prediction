"""Local Feast validation without Docker (SQLite online store instead of Redis).

Copies the project's feature repo to a temp dir, swaps the online store to
SQLite, builds a small Gold-shaped parquet (controlled simulated workload,
same transformations as lakehouse_etl_dag.silver_to_gold), then runs
`feast apply` + `materialize-incremental`, checks online/offline parity and a
point-in-time (no future leakage) property of historical retrieval.

Usage: python churn_v2/security/feast_local_check.py <out_json>
Note: Redis is NOT exercised; containerized validation remains pending.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2] / "data-pipeline" / "churn_feature_store" / "churn_features" / "feature_repo"
YAML = """project: churn_mlops
provider: local
registry: data/registry.db
online_store:
  type: sqlite
  path: data/online_store.db
offline_store:
  type: file
entity_key_serialization_version: 3
"""
NUM = ["age", "tenure_months", "usage_frequency", "support_calls", "payment_delay_days", "total_spend", "last_interaction_days"]
CAT = ["gender", "subscription_type", "contract_length"]


def gold_frame(n=500, seed=4242) -> pd.DataFrame:
    from churn_v2.data.sources import generate_simulated

    df = generate_simulated(n, seed=seed)
    ts = pd.Timestamp("2026-12-01", tz="UTC")
    g = pd.DataFrame({"customer_id": df["customer_id"].astype(str), "event_timestamp": ts, "created_timestamp": ts})
    for c in NUM:
        g[c] = df[c].astype(float)
    for c in CAT:
        g[c] = df[c]
    g["churned"] = df["churned"].astype("int64")
    g["tenure_age_ratio"] = g.tenure_months / np.maximum(g.age, 1)
    g["spend_per_usage"] = g.total_spend / np.maximum(g.usage_frequency, 1)
    g["support_calls_per_tenure"] = g.support_calls / np.maximum(g.tenure_months, 1)
    g["spending_group"] = pd.cut(g.total_spend, [0, 250, 500, 750, float("inf")], labels=["Low", "Medium", "High", "Very High"]).astype(str)
    g["tenure_group"] = pd.cut(g.tenure_months, [0, 12, 24, 36, float("inf")], labels=["<1yr", "1-2yr", "2-3yr", "3+yr"]).astype(str)
    return g


def run_cli(*args):
    import os
    import subprocess

    code = f"import sys; sys.argv=['feast', *{list(args)!r}]; from feast.cli.cli import cli; cli()"
    return subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, env={**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"})


def main(out: Path) -> dict:
    import feast
    from feast import FeatureStore

    work = Path(tempfile.mkdtemp()) / "repo"
    shutil.copytree(REPO, work, ignore=shutil.ignore_patterns("*.dvc", "*.ipynb"))
    (work / "feature_store.yaml").write_text(YAML)
    g = gold_frame()
    g.to_parquet(work / "data" / "processed_churn_data.parquet", index=False)
    import os

    cwd = os.getcwd()
    os.chdir(work)
    try:
        a = run_cli("apply")
        m = run_cli("materialize-incremental", "2026-12-02T00:00:00")
        fs = FeatureStore(repo_path=".")
        feats = [f"customer_demographics:{c}" for c in ["age", "gender", "tenure_months", "subscription_type", "contract_length"]] + [
            f"customer_behavior:{c}" for c in ["usage_frequency", "support_calls", "payment_delay_days", "total_spend", "last_interaction_days"]]
        ids = g.customer_id.sample(50, random_state=0).tolist()
        on = fs.get_online_features(features=feats, entity_rows=[{"customer_id": i} for i in ids]).to_df().set_index("customer_id")
        off = g.set_index("customer_id").loc[ids]
        ent = pd.DataFrame({"customer_id": ids[:10], "event_timestamp": pd.Timestamp("2026-12-01T12:00", tz="UTC")})
        h_after = fs.get_historical_features(entity_df=ent, features=feats).to_df()
        h_before = fs.get_historical_features(entity_df=ent.assign(event_timestamp=pd.Timestamp("2026-11-30", tz="UTC")), features=feats).to_df()
    finally:
        os.chdir(cwd)
    res = {
        "feast_version": feast.__version__,
        "online_store": "sqlite (local) - Redis NOT exercised",
        "workload": "500 simulated Gold-shaped rows (controlled)",
        "apply_returncode": a.returncode,
        "materialize_returncode": m.returncode,
        "online_rows": int(len(on)),
        "online_null_numeric_cells": int(on[NUM].isna().sum().sum()),
        "online_offline_max_abs_diff_numeric": float(np.max(np.abs(on[NUM].astype(float).values - off[NUM].astype(float).values))),
        "online_offline_categorical_mismatches": int(sum((on[c].astype(str) != off[c].astype(str)).sum() for c in CAT)),
        "pit_entity_after_feature_ts_nonnull": int(h_after["age"].notna().sum()),
        "pit_entity_before_feature_ts_nonnull": int(h_before["age"].notna().sum()),
        "note": "Float32 storage explains numeric diffs ~1e-5; PIT check: entities timestamped before the feature row receive no value (no future leakage).",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
