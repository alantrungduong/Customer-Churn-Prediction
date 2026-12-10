import numpy as np
import pandas as pd
import pytest

from churn_v2 import config
from churn_v2.evaluation.calibration import ProbabilityCalibrator
from churn_v2.governance.promotion import GatePolicy, LocalModelRegistry, evaluate_gate
from churn_v2.models.registry import ExperimentSpec
from churn_v2.models.training import fit_final
from churn_v2.monitoring.drift import drift_report
from churn_v2.monitoring.psi import fit_bins, psi
from churn_v2.serving.bundle import InferenceInputError, ModelBundle

rng = np.random.default_rng(1)


# ------------------------------------------------------------------ PSI
def test_psi_zero_for_identical_and_large_for_shift():
    ref = pd.Series(rng.normal(0, 1, 20000))
    spec = fit_bins(ref)
    assert psi(spec, ref)["psi"] < 1e-9
    assert psi(spec, pd.Series(rng.normal(0, 1, 20000)))["psi"] < 0.01
    assert psi(spec, pd.Series(rng.normal(1.0, 1, 20000)))["psi"] > 0.25


def test_psi_handles_missing_out_of_range_and_empty_bins():
    ref = pd.Series(rng.uniform(0, 10, 5000))
    spec = fit_bins(ref)
    cur = pd.Series(np.r_[rng.uniform(50, 60, 100), [np.nan] * 50])  # all out of range + missing
    res = psi(spec, cur)
    assert np.isfinite(res["psi"]) and res["psi"] > 1
    assert "__MISSING__" in set(res["bins"]["bin"])


def test_psi_categorical_with_unseen_level():
    ref = pd.Series(["a"] * 500 + ["b"] * 500)
    spec = fit_bins(ref)
    res = psi(spec, pd.Series(["a"] * 500 + ["c"] * 500))
    assert res["psi"] > 0.25 and "__OTHER__" in set(res["bins"]["bin"])


def test_psi_with_scores_concentrated_near_one():
    # regression: near-identical quantile edges used to produce duplicate bin labels
    ref = pd.Series(np.r_[np.full(5000, 0.99991), np.linspace(0.99990, 0.99999, 5000), rng.uniform(0, 1, 500)])
    spec = fit_bins(ref)
    assert np.isfinite(psi(spec, ref)["psi"])


def test_reference_bins_are_fixed():
    ref = pd.Series(rng.normal(size=1000))
    spec = fit_bins(ref)
    edges = list(spec.edges)
    psi(spec, pd.Series(rng.normal(3, 1, 1000)))
    assert spec.edges == edges


def test_drift_report_status_and_no_concept_drift_claim(sim_df):
    ref = sim_df.iloc[:2000]
    same = sim_df.iloc[2000:]
    rep = drift_report(ref, same)
    assert rep["status"] == "ok"
    shifted = same.assign(support_calls=np.clip(same["support_calls"] + 4, 0, 10))
    rep2 = drift_report(ref, shifted)
    assert rep2["status"] == "alert"
    assert rep2["features"].set_index("feature").loc["support_calls", "csi_status"] == "major"
    assert "concept" not in str(rep2).lower() or "performance_current" in rep2


# ------------------------------------------------------------------ gate
GOOD = {"roc_auc": 0.80, "ece": 0.02, "brier": 0.18}


def test_gate_blocks_on_any_failed_check():
    pol = GatePolicy(min_roc_auc=0.7, max_ece=0.05)
    assert evaluate_gate("m", GOOD, pol, True).state == "pending_human_approval"
    assert evaluate_gate("m", {**GOOD, "ece": 0.2}, pol, True).state == "rejected"
    assert evaluate_gate("m", GOOD, pol, data_validation_passed=False).state == "rejected"
    assert evaluate_gate("m", GOOD, pol, True, champion_metrics={"roc_auc": 0.85}).state == "rejected"
    assert evaluate_gate("m", GOOD, pol, True, score_psi=0.4).state == "rejected"


def test_registry_requires_approval_and_supports_rollback(tmp_path):
    reg = LocalModelRegistry(tmp_path)
    pol = GatePolicy()
    rejected = evaluate_gate("bad", {**GOOD, "roc_auc": 0.5}, pol, True)
    assert reg.register("bad", "x", {}, rejected) is None
    v1 = reg.register("m1", "a1", {}, evaluate_gate("m1", GOOD, pol, True))
    with pytest.raises(PermissionError):
        reg.promote(v1)  # not yet approved
    reg.approve(v1, reviewer="tester")
    reg.promote(v1)
    v2 = reg.register("m2", "a2", {}, evaluate_gate("m2", GOOD, pol, True))
    reg.approve(v2, reviewer="tester")
    reg.promote(v2)
    assert reg.champion()["version"] == v2
    assert reg.rollback() == v1 and reg.champion()["version"] == v1
    events = [e["event"] for e in reg.audit.entries()]
    assert "registration_blocked" in events and "rolled_back" in events


# ------------------------------------------------------------------ bundle
@pytest.fixture(scope="module")
def bundle(sim_split):
    tr, va, ca = sim_split["train"], sim_split["validation"], sim_split["calibration"]
    pipe, _ = fit_final(ExperimentSpec("logistic_regression"), tr[config.RAW_FEATURES], tr[config.TARGET])
    cal = ProbabilityCalibrator("sigmoid").fit(pipe.predict_proba(ca[config.RAW_FEATURES])[:, 1], ca[config.TARGET])
    return ModelBundle(pipe, cal, threshold=0.4)


def test_bundle_probability_semantics(bundle, sim_split):
    va = sim_split["validation"]
    out = bundle.predict_frame(va)
    assert out["probability_churn"].between(0, 1).all()
    np.testing.assert_array_equal(out["predicted_class"], (out["probability_churn"] >= 0.4).astype(int))
    # confidence is the probability of the predicted class, not P(churn)
    np.testing.assert_allclose(out["confidence"], np.where(out["predicted_class"] == 1, out["probability_churn"], 1 - out["probability_churn"]))
    # positive class mapping: raw probability equals model column for class 1
    raw = bundle.pipeline.predict_proba(va[config.RAW_FEATURES])[:, list(bundle.pipeline.classes_).index(1)]
    np.testing.assert_allclose(out["probability_churn_raw"], raw)
    # higher support calls -> higher churn probability (direction sanity on known DGP)
    lo = va.assign(support_calls=0.0)
    hi = va.assign(support_calls=10.0)
    assert bundle.predict_frame(hi)["probability_churn"].mean() > bundle.predict_frame(lo)["probability_churn"].mean()


def test_bundle_rejects_bad_input_loudly(bundle, sim_split):
    va = sim_split["validation"].head(5)
    with pytest.raises(InferenceInputError):
        bundle.predict_frame(va.drop(columns=["age"]))
    with pytest.raises(InferenceInputError):
        bundle.predict_frame(va.assign(age="abc"))
    with pytest.raises(InferenceInputError):
        bundle.predict_frame(va.assign(age=np.nan))
    assert len(bundle.predict_frame(va.assign(age=np.nan), allow_missing=True)) == 5


def test_bundle_serialization_roundtrip(bundle, sim_split, tmp_path):
    va = sim_split["validation"]
    path = bundle.save(tmp_path / "bundle.joblib")
    loaded = ModelBundle.load(path)
    pd.testing.assert_frame_equal(bundle.predict_frame(va), loaded.predict_frame(va))
    assert loaded.calibrator.method == "sigmoid"
