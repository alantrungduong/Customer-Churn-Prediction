"""Regression tests: deployment eligibility is blocked when any mandatory gate fails."""
import numpy as np
import pytest

from churn_v2 import config
from churn_v2.data.sources import generate_simulated
from churn_v2.evaluation.calibration import ProbabilityCalibrator
from churn_v2.governance import policy as P
from churn_v2.governance.promotion import GatePolicy, LocalModelRegistry, evaluate_gate
from churn_v2.models.registry import ExperimentSpec
from churn_v2.models.training import fit_final
from churn_v2.serving.bundle import ModelBundle

POL = P.DeploymentPolicy(min_roc_auc=0.60, min_ks=0.15)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    # larger than the shared fixture so segment-level ECE is not dominated by noise
    from churn_v2.data.splits import stratified_split

    sim_split = stratified_split(generate_simulated(20000, seed=17), seed=3)
    tr, va = sim_split["train"], sim_split["validation"]
    pipe, _ = fit_final(ExperimentSpec("logistic_regression"), tr[config.RAW_FEATURES], tr[config.TARGET])
    b = ModelBundle(pipe, ProbabilityCalibrator("none").fit(np.zeros(2), np.array([0, 1])), 0.5,
                    metadata={"split_manifest": sim_split.manifest, "calibration": "none"})
    path = b.save(tmp_path_factory.mktemp("b") / "bundle.joblib")
    return b, path, tr, va


def test_good_model_passes_b_c(setup):
    b, _, _, va = setup
    y, p = P._validation_scores(b, va)
    assert P.gate_b_discrimination(y, p, POL).status == P.PASS
    assert P.gate_c_calibration(y, p, POL).status == P.PASS


def test_gate_b_blocks_random_scores(setup):
    _, _, _, va = setup
    y = va[config.TARGET].to_numpy()
    rnd = np.random.default_rng(0).random(len(y))
    assert P.gate_b_discrimination(y, rnd, POL).status == P.FAIL


def test_gate_c_blocks_miscalibrated_probabilities(setup):
    b, _, _, va = setup
    y, p = P._validation_scores(b, va)
    assert P.gate_c_calibration(y, p ** 3, POL).status == P.FAIL  # same ranking, wrong probabilities


def test_gate_d_blocks_shifted_population_and_flags_missing_evidence(setup):
    b, _, tr, va = setup
    shifted = generate_simulated(3000, seed=5, days=10, drift={"support_calls_shift": 6, "payment_delay_shift": 10})
    assert P.gate_d_stability(b, tr, va, POL, target=shifted, target_label="shifted").status == P.FAIL
    assert P.gate_d_stability(b, tr, va, POL, target=None, target_label="unknown", target_required=True).status == P.NOT_VERIFIED
    assert P.gate_d_stability(b, tr, va, POL, target=None, target_required=False).status == P.PASS


def test_gate_e_blocks_tampered_artifact(setup):
    _, path, _, va = setup
    assert P.gate_e_deployment(path, P.file_sha256(path), va, POL).status == P.PASS
    assert P.gate_e_deployment(path, "0" * 64, va, POL).status == P.FAIL


def test_gate_f_rejects_placeholder_reviewer():
    ok = P.gate_f_human({"reviewer": "Jane Reviewer"}, ["gate_decision", "approved"], True)
    assert ok.status == P.PASS
    assert P.gate_f_human({"reviewer": "repository-owner (demo)"}, ["gate_decision", "approved"], True).status == P.FAIL
    assert P.gate_f_human(None, ["gate_decision"], None).status != P.PASS


def _gates(**status):
    names = ["A_data_quality", "B_discrimination", "C_calibration", "D_stability_robustness", "E_deployment_reliability", "F_human_approval"]
    return {n: P.GateResult(n, status.get(n, P.PASS)) for n in names}


def test_decision_precedence():
    assert P.decide(_gates())["deployment_eligibility"] == "ELIGIBLE"
    assert P.decide(_gates(F_human_approval=P.FAIL))["deployment_eligibility"] == "PENDING_HUMAN_APPROVAL"
    assert P.decide(_gates(D_stability_robustness=P.NOT_VERIFIED, F_human_approval=P.FAIL))["deployment_eligibility"] == "NOT_VERIFIED"
    assert P.decide(_gates(C_calibration=P.FAIL))["deployment_eligibility"] == "BLOCKED"
    d = P.decide(_gates(D_stability_robustness=P.FAIL))
    assert d["deployment_eligibility"] == "BLOCKED" and d["selection_eligible"]  # selected != deployable


def test_revoked_champion_keeps_history(tmp_path):
    reg = LocalModelRegistry(tmp_path)
    v = reg.register("m", "a", {"val_auc": 0.8}, evaluate_gate("m", {"roc_auc": 0.8, "ece": 0.01}, GatePolicy(), True))
    reg.approve(v, "Jane Reviewer")
    reg.promote(v)
    assert reg.revoke_champion("policy change") == v
    assert reg.champion() is None
    events = [e["event"] for e in reg.audit.entries()]
    assert events[-1] == "champion_revoked" and "promoted" in events
    assert reg.state["versions"][v]["state"] == "approval_revoked"
