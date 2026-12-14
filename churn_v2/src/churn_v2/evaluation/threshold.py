"""Decision-threshold selection (always on validation data, never on test)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from churn_v2.evaluation.metrics import threshold_metrics


@dataclass(frozen=True)
class CostModel:
    """Business cost assumptions for a retention campaign (documented, illustrative).

    * ``cost_fp``: cost of contacting a customer who would not have churned
      (incentive given away + contact cost).
    * ``cost_fn``: cost of missing a churner (lost margin).
    Units are relative; only the ratio matters for the optimal threshold.
    """

    cost_fp: float = 1.0
    cost_fn: float = 5.0


def threshold_grid(y, p, grid=None) -> pd.DataFrame:
    grid = np.round(np.linspace(0.01, 0.99, 99), 2) if grid is None else np.asarray(grid)
    return pd.DataFrame([threshold_metrics(y, p, t) for t in grid])


def select_threshold(y, p, objective: str = "f1", cost: CostModel | None = None, grid=None) -> dict:
    """Return the threshold optimising ``objective`` on the given (validation) data.

    objective: ``f1`` | ``youden`` (TPR - FPR) | ``cost`` (expected cost) | ``fixed_0.5``.
    """
    if objective == "fixed_0.5":
        return {"threshold": 0.5, "objective": objective, "value": float("nan")}
    tab = threshold_grid(y, p, grid)
    if objective == "f1":
        score = tab["f1"]
    elif objective == "youden":
        score = tab["recall"] - tab["fpr"]
    elif objective == "cost":
        cost = cost or CostModel()
        n = len(np.asarray(y))
        score = -(tab["fp"] * cost.cost_fp + tab["fn"] * cost.cost_fn) / n
    else:
        raise ValueError(objective)
    best = int(np.argmax(score.to_numpy()))
    return {"threshold": float(tab.loc[best, "threshold"]), "objective": objective, "value": float(score.iloc[best])}


def expected_cost(y, p, threshold: float, cost: CostModel) -> float:
    m = threshold_metrics(y, p, threshold)
    return (m["fp"] * cost.cost_fp + m["fn"] * cost.cost_fn) / len(np.asarray(y))
