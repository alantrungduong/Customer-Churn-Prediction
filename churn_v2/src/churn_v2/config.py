"""Project-wide constants: paths, seeds and canonical feature schema.

All paths can be overridden with environment variables so that the same code
runs locally, in CI and inside containers without hard-coded absolute paths.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]          # .../churn_v2
REPO_ROOT = PROJECT_ROOT.parent                  # repository root

DATA_DIR = Path(os.environ.get("CHURN_V2_DATA_DIR", PROJECT_ROOT / "data"))
ARTIFACT_DIR = Path(os.environ.get("CHURN_V2_ARTIFACT_DIR", PROJECT_ROOT / "artifacts"))
RESULTS_DIR = Path(os.environ.get("CHURN_V2_RESULTS_DIR", REPO_ROOT / "docs" / "v2" / "results"))
FIGURES_DIR = Path(os.environ.get("CHURN_V2_FIGURES_DIR", REPO_ROOT / "docs" / "v2" / "figures"))

GLOBAL_SEED = 20261210

TARGET = "churned"
ID_COL = "customer_id"

NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "usage_frequency",
    "support_calls",
    "payment_delay_days",
    "total_spend",
    "last_interaction_days",
]
NOMINAL_FEATURES = ["gender"]
# Categorical features with a genuine business order (used only where an
# ordinal encoding is explicitly requested; one-hot is the default).
ORDINAL_FEATURES = {
    "subscription_type": ["Basic", "Standard", "Premium"],
    "contract_length": ["Monthly", "Quarterly", "Annual"],
}
CATEGORICAL_FEATURES = NOMINAL_FEATURES + list(ORDINAL_FEATURES)
RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Mapping from the original Kaggle column names to the canonical schema.
KAGGLE_COLUMN_MAP = {
    "CustomerID": ID_COL,
    "Age": "age",
    "Gender": "gender",
    "Tenure": "tenure_months",
    "Usage Frequency": "usage_frequency",
    "Support Calls": "support_calls",
    "Payment Delay": "payment_delay_days",
    "Subscription Type": "subscription_type",
    "Contract Length": "contract_length",
    "Total Spend": "total_spend",
    "Last Interaction": "last_interaction_days",
    "Churn": TARGET,
}

# Valid value domains (documented in DATA_DICTIONARY.md).
NUMERIC_DOMAINS = {
    "age": (18, 100),
    "tenure_months": (0, 120),
    "usage_frequency": (0, 31),
    "support_calls": (0, 50),
    "payment_delay_days": (0, 90),
    "total_spend": (0, 100_000),
    "last_interaction_days": (0, 365),
}
CATEGORY_DOMAINS = {
    "gender": ["Female", "Male"],
    "subscription_type": ["Basic", "Standard", "Premium"],
    "contract_length": ["Monthly", "Quarterly", "Annual"],
}

KAGGLE_DATASET = "mohamed444ashraf/customer-churn-data"
KAGGLE_FILES = {
    "kaggle_train": "customer_churn_dataset-training-master.csv",
    "kaggle_test": "customer_churn_dataset-testing-master.csv",
}
# SHA-256 of the files as downloaded on 2026-12-10 (version 1 of the dataset).
KAGGLE_SHA256 = {
    "kaggle_train": "a41be7b96fb85110521bf03d1530879e9ca94b9f5de19866757f6d184300fff7",
    "kaggle_test": "330af932f2dc1cae917f3bd0fb29395c4021319dd906189b7dc257d0ad58a617",
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, ARTIFACT_DIR, RESULTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
