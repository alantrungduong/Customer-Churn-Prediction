"""Profile A - Quick Start (no downloads, no Docker, < 1 minute).

Generates a small controlled simulated dataset, applies the same protocol as
the full campaign at small scale (split -> fit -> calibrate on the calibration
split -> cost threshold on validation -> locked-test evaluation), saves a
ModelBundle and prints demo predictions.

Results are written to a temporary/output directory, never to the committed
results of the main campaign.

Usage: python -m churn_v2.pipelines.quickstart [--out DIR] [--n 20000]
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from churn_v2 import config
from churn_v2.data.sources import generate_simulated
from churn_v2.data.splits import TestSetGuard, stratified_split
from churn_v2.data.validation import assert_valid
from churn_v2.evaluation.calibration import ProbabilityCalibrator
from churn_v2.evaluation.metrics import full_report
from churn_v2.evaluation.threshold import CostModel, select_threshold
from churn_v2.models.registry import ExperimentSpec
from churn_v2.models.training import fit_final
from churn_v2.serving.bundle import ModelBundle


def main(out: Path, n: int = 20000, seed: int = 123) -> dict:
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    df = generate_simulated(n, seed=seed)
    assert_valid(df)
    sp = stratified_split(df, seed=seed, dataset_name=f"quickstart_sim_{n}")
    X = lambda d: d[config.RAW_FEATURES]  # noqa: E731
    y = lambda d: d[config.TARGET]  # noqa: E731
    pipe, _ = fit_final(ExperimentSpec("logistic_regression"), X(sp["train"]), y(sp["train"]))
    cal = ProbabilityCalibrator("sigmoid").fit(pipe.predict_proba(X(sp["calibration"]))[:, 1], y(sp["calibration"]))
    q_va = cal.transform(pipe.predict_proba(X(sp["validation"]))[:, 1])
    thr = select_threshold(y(sp["validation"]), q_va, "cost", CostModel(1, 5))["threshold"]
    bundle = ModelBundle(pipe, cal, thr, metadata={"profile": "A_quickstart", "split_manifest": sp.manifest})
    bundle.save(out / "quickstart_bundle.joblib")
    te = TestSetGuard(sp["test"], out / "test_access_log.jsonl").open("final_evaluation")
    pred = bundle.predict_frame(te)
    rep = full_report(te[config.TARGET].to_numpy(), pred["probability_churn"].to_numpy(), thr)
    bayes = full_report(te[config.TARGET].to_numpy(), te["p_true"].to_numpy(), thr)
    summary = {
        "profile": "A_quickstart (simulated data, controlled)",
        "n_rows": n,
        "test_roc_auc": rep["roc_auc"],
        "test_bayes_reference_auc": bayes["roc_auc"],
        "test_ece": rep["ece"],
        "test_brier": rep["brier"],
        "threshold": thr,
        "seconds": round(time.perf_counter() - t0, 1),
        "demo_predictions": pred.head(3).round(4).to_dict(orient="records"),
    }
    (out / "quickstart_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "churn_v2_quickstart")
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    print(json.dumps(main(a.out, a.n), indent=2, default=float))
