"""End-to-end: generate -> validate -> split -> CV/HPO -> fit -> calibrate ->
threshold -> bundle -> serialize -> score -> drift -> gate -> registry.

Runs offline in < 1 minute on a small simulated dataset."""
import numpy as np
import pytest

from churn_v2 import config
from churn_v2.data.sources import generate_simulated
from churn_v2.data.splits import TestSetGuard, load_split, save_split, stratified_split
from churn_v2.data.validation import assert_valid
from churn_v2.evaluation.calibration import ProbabilityCalibrator
from churn_v2.evaluation.metrics import full_report
from churn_v2.evaluation.threshold import CostModel, select_threshold
from churn_v2.governance.promotion import GatePolicy, LocalModelRegistry, evaluate_gate
from churn_v2.models.registry import ExperimentSpec
from churn_v2.models.training import fit_final, optimise
from churn_v2.monitoring.drift import drift_report
from churn_v2.serving.bundle import ModelBundle

pytestmark = pytest.mark.integration


def XY(d):
    return d[config.RAW_FEATURES], d[config.TARGET]


def test_full_lifecycle(tmp_path):
    df = generate_simulated(8000, seed=21)
    assert_valid(df)
    save_split(stratified_split(df, seed=3, dataset_name="e2e"), tmp_path / "split")
    sp = load_split(tmp_path / "split")  # verifies hashes
    tr, va, ca = sp["train"], sp["validation"], sp["calibration"]
    guard = TestSetGuard(sp["test"], tmp_path / "access.jsonl")

    hpo = optimise(ExperimentSpec("logistic_regression"), *XY(tr), n_trials=4, timeout_s=60, n_splits=3)
    spec = ExperimentSpec("logistic_regression", hpo["best_params"])
    pipe, _ = fit_final(spec, *XY(tr))
    cal = ProbabilityCalibrator("sigmoid").fit(pipe.predict_proba(XY(ca)[0])[:, 1], XY(ca)[1])
    q_va = cal.transform(pipe.predict_proba(XY(va)[0])[:, 1])
    thr = select_threshold(XY(va)[1], q_va, "cost", CostModel(1, 5))["threshold"]
    bundle = ModelBundle(pipe, cal, thr, metadata={"split": sp.manifest})
    path = bundle.save(tmp_path / "bundle.joblib")
    online = ModelBundle.load(path)

    te = guard.open("final_evaluation")
    out = online.predict_frame(te)
    rep = full_report(te[config.TARGET].to_numpy(), out["probability_churn"].to_numpy(), thr)
    # simulated Bayes ceiling is ~0.67 AUC; a correct pipeline lands close to it
    assert 0.60 < rep["roc_auc"] < 0.72
    assert rep["ece"] < 0.06
    # calibrated probabilities track the true probabilities
    assert np.mean(np.abs(out["probability_churn"] - te["p_true"])) < 0.06
    # offline/online consistency
    np.testing.assert_allclose(bundle.predict_frame(te)["probability_churn"], out["probability_churn"])

    # monitoring: same-distribution data is stable, drifted data alerts
    ref_score = online.predict_frame(tr)["probability_churn"].to_numpy()
    ok = drift_report(tr, te, ref_score, out["probability_churn"].to_numpy())
    assert ok["status"] == "ok"
    drifted = generate_simulated(2000, seed=99, days=10, drift={"support_calls_shift": 6})
    alert = drift_report(tr, drifted, ref_score, online.predict_frame(drifted)["probability_churn"].to_numpy())
    assert alert["status"] in {"warning", "alert"}

    # governance: gate on validation metrics, registry requires approval
    val_metrics = full_report(XY(va)[1].to_numpy(), q_va)
    decision = evaluate_gate("lr", val_metrics, GatePolicy(min_roc_auc=0.6, max_ece=0.06), True)
    reg = LocalModelRegistry(tmp_path / "reg")
    v = reg.register("lr", str(path), {}, decision)
    assert v is not None and reg.champion() is None
    reg.approve(v, "tester")
    reg.promote(v)
    assert reg.champion()["version"] == v
    assert guard.accesses == ["final_evaluation"]
