"""Re-check how headline metrics were computed (Release Hardening §2).

Uses the saved final predictions (no retraining, no new test-set decisions).
The original results are left untouched; findings go to
``docs/v2/results/metric_verification.json``.

Checks
------
1. Bayes AUC reference: AUC of the true probability p_true on the same test rows.
   This is a *finite-sample* quantity with its own sampling error; a fitted model
   can exceed it on a given sample by chance. We report its bootstrap CI, the
   paired bootstrap of (model - Bayes) and how often the model exceeds it.
2. ECE: sensitivity to binning (quantile vs uniform, 5-20 bins) and the
   *noise floor* = ECE of the perfectly calibrated p_true on the same rows.
3. Probability deviation: mean |p_hat - p_true| with bootstrap CI, RMSE.
4. Bootstrap CIs: stability w.r.t. number of resamples and stratification.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from churn_v2 import config
from churn_v2.data.splits import load_split
from churn_v2.evaluation.bootstrap import bootstrap_ci, paired_bootstrap_diff
from churn_v2.evaluation.metrics import expected_calibration_error


def _bootstrap_mean(x: np.ndarray, n_boot: int, seed: int) -> dict:
    """Plain row bootstrap of a mean (bootstrap_ci casts its first argument to int
    labels, so it must not be used for continuous quantities such as |p - p_true|)."""
    rng = np.random.default_rng(seed)
    stats = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return {"estimate": float(x.mean()), "ci_low": float(np.quantile(stats, 0.025)), "ci_high": float(np.quantile(stats, 0.975)), "n_boot": n_boot}


def main() -> dict:
    split = load_split(config.DATA_DIR / "simulated" / "dev")
    te = split["test"]  # p_true is a property of the data rows; no model decision is made here
    pred = pd.read_parquet(config.ARTIFACT_DIR / "simulated" / "final_predictions_test.parquet")
    d = te.merge(pred, on=config.ID_COL)
    y, p, pt = d["y"].to_numpy(), d["p"].to_numpy(), d["p_true"].to_numpy()
    out: dict = {"n_test": int(len(d))}

    # 1. Bayes reference
    rng = np.random.default_rng(0)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    exceed, diffs = 0, []
    for _ in range(1000):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        dm = roc_auc_score(y[idx], p[idx]) - roc_auc_score(y[idx], pt[idx])
        diffs.append(dm)
        exceed += dm > 0
    out["auc"] = {
        "model": bootstrap_ci(y, p, roc_auc_score, n_boot=1000, seed=1),
        "bayes_reference_p_true": bootstrap_ci(y, pt, roc_auc_score, n_boot=1000, seed=1),
        "paired_model_minus_bayes": paired_bootstrap_diff(y, pt, p, roc_auc_score, n_boot=1000, seed=2),
        "share_of_bootstrap_samples_model_exceeds_bayes": exceed / 1000,
        "note": "Finite-sample reference, not an absolute bound: the AUC of p_true on 15,001 rows has its own sampling error.",
    }
    # population-level Bayes AUC from a large independent simulation (same generator, other seed)
    from churn_v2.data.sources import generate_simulated

    big = generate_simulated(1_000_000, seed=999)
    out["auc"]["bayes_population_estimate_1M_rows"] = float(roc_auc_score(big[config.TARGET], big["p_true"]))

    # 2. ECE sensitivity and noise floor
    ece = {}
    for strat in ("quantile", "uniform"):
        for nb in (5, 10, 15, 20):
            ece[f"{strat}_{nb}"] = {"model": expected_calibration_error(y, p, nb, strat), "p_true_noise_floor": expected_calibration_error(y, pt, nb, strat)}
    out["ece"] = ece
    out["ece"]["reported_definition"] = "quantile bins, 10 bins (churn_v2.evaluation.metrics.expected_calibration_error defaults)"

    # 3. probability deviation
    out["probability_deviation"] = {
        "mae_vs_p_true": _bootstrap_mean(np.abs(p - pt), n_boot=1000, seed=3),
        "rmse_vs_p_true": float(np.sqrt(np.mean((p - pt) ** 2))),
        "max_abs_deviation": float(np.max(np.abs(p - pt))),
    }
    # 4. bootstrap stability
    out["bootstrap_stability_auc"] = {
        f"B{b}_{'strat' if s else 'plain'}": {k: v for k, v in bootstrap_ci(y, p, roc_auc_score, n_boot=b, seed=4, stratified=s).items() if k in ("ci_low", "ci_high")}
        for b in (500, 2000) for s in (True, False)
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "metric_verification.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps(r, indent=1, default=float)[:3500])
