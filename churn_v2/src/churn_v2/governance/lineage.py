"""Experiment lineage: git commit, environment and dataset fingerprints."""
from __future__ import annotations

import platform
import subprocess
import sys
from importlib import metadata

from churn_v2 import config

PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost", "optuna", "shap", "imbalanced-learn"]


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=config.REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def environment() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(), "packages": versions}


def lineage_record(dataset_manifest: dict | None = None, extra: dict | None = None) -> dict:
    return {"git": git_info(), "environment": environment(), "dataset": dataset_manifest, **(extra or {})}
