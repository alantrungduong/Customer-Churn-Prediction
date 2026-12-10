"""Phase 1: build immutable, versioned datasets and split manifests.

Outputs (under ``config.DATA_DIR``; data files are git-ignored, manifests are
copied to ``docs/v2/results``):

    kaggle/dev/{train,validation,calibration,test}.parquet + split_manifest.json
    kaggle/external_test.parquet       (Kaggle testing file, external shift set)
    simulated/dev/...  + split_manifest.json   (ground-truth controlled)
    simulated/monitoring_stream.parquet  (30 simulated days with injected drift)
    dataset_manifest.json, data_quality.json

Usage: ``python -m churn_v2.pipelines.prepare_data``
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from churn_v2 import config
from churn_v2.data.sources import generate_simulated, load_kaggle, sha256_file
from churn_v2.data.splits import frame_hash, save_split, stratified_split
from churn_v2.data.validation import validate_frame

SIM_DEV_N = 100_000
SIM_DEV_SEED = 101
SIM_STREAM_SEED = 202


def _dq(df: pd.DataFrame, name: str) -> dict:
    rep = validate_frame(df)
    num = df[config.NUMERIC_FEATURES]
    return {
        "dataset": name,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "validation_passed": rep.passed,
        "errors": rep.errors,
        "warnings": rep.warnings,
        "missing_cells": int(df[config.RAW_FEATURES].isna().sum().sum()),
        "duplicate_ids": int(df[config.ID_COL].duplicated().sum()),
        "duplicate_feature_rows": rep.stats.get("duplicate_feature_rows"),
        "prevalence": float(df[config.TARGET].mean()),
        "numeric_min": num.min().round(4).to_dict(),
        "numeric_max": num.max().round(4).to_dict(),
        "category_levels": {c: sorted(df[c].astype(str).unique().tolist()) for c in config.CATEGORICAL_FEATURES},
    }


def main() -> dict:
    config.ensure_dirs()
    out = config.DATA_DIR
    manifest: dict = {"created_by": "churn_v2.pipelines.prepare_data", "datasets": {}}
    quality: list[dict] = []

    # ---------------- Kaggle development data (training file)
    dev = load_kaggle("kaggle_train")
    quality.append(_dq(dev, "kaggle_train"))
    split = stratified_split(dev, seed=config.GLOBAL_SEED, dataset_name="kaggle_train", dataset_sha256=config.KAGGLE_SHA256["kaggle_train"])
    save_split(split, out / "kaggle" / "dev")
    manifest["datasets"]["kaggle_train"] = {
        "source": f"kaggle:{config.KAGGLE_DATASET}/{config.KAGGLE_FILES['kaggle_train']}",
        "raw_sha256": config.KAGGLE_SHA256["kaggle_train"],
        "rows_after_loading": int(len(dev)),
        "dropped_rows": "1 fully-empty row (all columns NaN)",
        "content_sha256": frame_hash(dev, [config.ID_COL, *config.RAW_FEATURES, config.TARGET]),
        "role": "development (train/validation/calibration/locked test)",
        "split_manifest": split.manifest,
    }

    # ---------------- Kaggle external test (testing file) - evaluation only
    ext = load_kaggle("kaggle_test")
    quality.append(_dq(ext, "kaggle_test"))
    ext_path = out / "kaggle" / "external_test.parquet"
    ext.to_parquet(ext_path, index=False)
    manifest["datasets"]["kaggle_test"] = {
        "source": f"kaggle:{config.KAGGLE_DATASET}/{config.KAGGLE_FILES['kaggle_test']}",
        "raw_sha256": config.KAGGLE_SHA256["kaggle_test"],
        "rows": int(len(ext)),
        "content_sha256": frame_hash(ext, [config.ID_COL, *config.RAW_FEATURES, config.TARGET]),
        "role": "external distribution-shift evaluation only (never used for selection)",
        "note": "CustomerID values overlap numerically with the training file but refer to different customers",
    }

    # ---------------- Simulated (ground-truth) development data
    sim = generate_simulated(SIM_DEV_N, seed=SIM_DEV_SEED)
    quality.append(_dq(sim, "simulated_dev"))
    sim_split = stratified_split(sim, seed=config.GLOBAL_SEED, dataset_name="simulated_dev")
    save_split(sim_split, out / "simulated" / "dev")
    manifest["datasets"]["simulated_dev"] = {
        "source": "churn_v2.data.sources.generate_simulated (mirrors data-simulator/simulate.py)",
        "seed": SIM_DEV_SEED,
        "rows": SIM_DEV_N,
        "content_sha256": frame_hash(sim, [config.ID_COL, *config.RAW_FEATURES, config.TARGET]),
        "role": "ground-truth controlled experiments (p_true known)",
        "split_manifest": sim_split.manifest,
    }

    # ---------------- Simulated monitoring stream (30 days, gradual drift)
    stream = generate_simulated(
        30 * 5000, seed=SIM_STREAM_SEED, days=30, start="2026-02-01",
        drift={"support_calls_shift": 3, "payment_delay_shift": 6, "intercept_shift": 0.08},
    )
    stream_path = out / "simulated" / "monitoring_stream.parquet"
    stream.to_parquet(stream_path, index=False)
    manifest["datasets"]["simulated_monitoring_stream"] = {
        "seed": SIM_STREAM_SEED,
        "rows": int(len(stream)),
        "days": 30,
        "drift": "support_calls +3, payment_delay +6 and churn intercept +0.08, linear over 30 days",
        "role": "simulation-based monitoring/backtesting only (not real history)",
        "file_sha256": sha256_file(stream_path),
    }

    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (out / "data_quality.json").write_text(json.dumps(quality, indent=2, default=str))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (config.RESULTS_DIR / "data_quality.json").write_text(json.dumps(quality, indent=2, default=str))
    return manifest


if __name__ == "__main__":
    m = main()
    for k, v in m["datasets"].items():
        print(k, v.get("rows", v.get("rows_after_loading")))
