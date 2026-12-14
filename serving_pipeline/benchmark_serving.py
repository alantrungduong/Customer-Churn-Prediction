"""Measured in-process latency/throughput of the FastAPI service.

Uses FastAPI's TestClient (no network, no uvicorn), so the numbers measure
request validation + preprocessing + model + response serialization +
background logging, NOT network or multi-worker throughput.

Usage: python serving_pipeline/benchmark_serving.py <bundle.joblib> [<validation.parquet>]
Writes docs/v2/results/serving_benchmark.json
"""
from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "api")]

PUBLIC = {"age": "Age", "tenure_months": "Tenure", "usage_frequency": "Usage_Frequency", "support_calls": "Support_Calls",
          "payment_delay_days": "Payment_Delay", "total_spend": "Total_Spend", "last_interaction_days": "Last_Interaction",
          "gender": "Gender", "subscription_type": "Subscription_Type", "contract_length": "Contract_Length"}
INTS = {"Age", "Tenure", "Usage_Frequency", "Support_Calls", "Payment_Delay", "Last_Interaction"}


def payload(row) -> dict:
    return {p: (int(row[c]) if p in INTS else float(row[c]) if p == "Total_Spend" else str(row[c])) for c, p in PUBLIC.items()}


def main(bundle_path: str, data_path: str | None):
    tmp = Path(tempfile.mkdtemp())
    os.environ["CHURN_V2_BUNDLE_PATH"] = str(Path(bundle_path).resolve())
    os.environ["PRODUCTION_LOG_PATH"] = str(tmp / "production.csv")
    os.environ["REFERENCE_DATA_PATH"] = str(tmp / "reference.csv")
    os.environ.pop("MODEL_URI", None)
    import main as app_main
    from fastapi.testclient import TestClient

    df = pd.read_parquet(data_path) if data_path else None
    rows = [payload(r) for _, r in df.head(2000).iterrows()]
    out = {"bundle": Path(bundle_path).name, "mode": "in-process TestClient (no network, single process)",
           "machine": {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count()}}
    with TestClient(app_main.app) as client:
        assert client.get("/health/ready").status_code == 200
        for r in rows[:20]:  # warm-up
            client.post("/predict/", json=r)
        lat = []
        for r in rows[:500]:
            t0 = time.perf_counter()
            resp = client.post("/predict/", json=r)
            lat.append((time.perf_counter() - t0) * 1000)
            assert resp.status_code == 200
        lat = np.array(lat)
        out["single"] = {"n_requests": int(len(lat)), "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)), "p99_ms": float(np.percentile(lat, 99)), "mean_ms": float(lat.mean())}
        bl = []
        for _ in range(5):
            batch = rows[:1000]
            t0 = time.perf_counter()
            resp = client.post("/predict/batch", json=batch)
            bl.append(time.perf_counter() - t0)
            assert resp.status_code == 200 and resp.json()["summary"]["succeeded"] == 1000, resp.text[:300]
        bl = np.array(bl)
        out["batch_1000"] = {"n_runs": 5, "median_s": float(np.median(bl)), "max_s": float(bl.max()), "records_per_s_median": float(1000 / np.median(bl))}
        resp = client.post("/predict/batch", json=rows[:1001])
        out["batch_limit_check"] = {"payload_records": 1001, "status_code": resp.status_code, "note": "MAX_BATCH_SIZE default 1000 is a configuration limit"}
    res_dir = ROOT.parent / "docs" / "v2" / "results"
    (res_dir / "serving_benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
