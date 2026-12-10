"""Synthetic churn-like data shared by the offline integration tests."""
import numpy as np
import pandas as pd

FEATURES = [
    "age", "gender", "tenure_months", "usage_frequency", "support_calls",
    "payment_delay_days", "subscription_type", "contract_length",
    "total_spend", "last_interaction_days",
]
TARGET = "churned"


def make_churn_data(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "customer_id": [f"c{i}" for i in range(n)],
            "age": rng.integers(18, 71, n),
            "gender": rng.choice(["Male", "Female"], n),
            "tenure_months": rng.integers(1, 61, n),
            "usage_frequency": rng.integers(1, 31, n),
            "support_calls": rng.integers(0, 11, n),
            "payment_delay_days": rng.integers(0, 31, n),
            "subscription_type": rng.choice(["Basic", "Standard", "Premium"], n, p=[0.4, 0.35, 0.25]),
            "contract_length": rng.choice(["Monthly", "Quarterly", "Annual"], n, p=[0.5, 0.3, 0.2]),
            "total_spend": rng.uniform(100, 1200, n).round(2),
            "last_interaction_days": rng.integers(1, 31, n),
        }
    )
    logit = (
        -2.0
        + 0.35 * df["support_calls"]
        + 0.06 * df["payment_delay_days"]
        - 0.05 * df["usage_frequency"]
        + df["contract_length"].map({"Monthly": 0.8, "Quarterly": 0.0, "Annual": -0.8})
    )
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df
