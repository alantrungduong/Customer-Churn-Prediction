"""Deployment-eligibility policy: Gates A-F.

Two decisions are deliberately separated:

* **Selection eligibility** - may this candidate be *chosen* among candidates?
  Uses only training/validation evidence (Gates B and C on validation).
* **Deployment eligibility** - may this bundle *serve a given population*?
  Requires every gate A-F to PASS for that scope. A scope whose population
  has not been evidenced is NOT_VERIFIED, and a scope whose evidence shows
  material shift or calibration failure is BLOCKED.

Evaluating eligibility on data that was already observed (e.g. the Kaggle
external file) is an assessment, not tuning: nothing here changes the model,
features, calibration or threshold. Thresholds are policy constants with a
stated rationale (see docs/v2/MODEL_APPROVAL_POLICY.md); they were not chosen
to make any particular model pass.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from churn_v2 import config
from churn_v2.data.splits import assert_disjoint
from churn_v2.data.validation import validate_frame
from churn_v2.evaluation.bootstrap import bootstrap_ci
from churn_v2.evaluation.metrics import full_report
from churn_v2.evaluation.segments import segment_table
from churn_v2.monitoring.psi import StabilityMonitor
from churn_v2.serving.bundle import InferenceInputError, ModelBundle

PASS, FAIL, NOT_VERIFIED = "PASS", "FAIL", "NOT_VERIFIED"
PLACEHOLDER_REVIEWERS = ("(demo)", "placeholder", "automated", "")


@dataclass
class DeploymentPolicy:
    # Gate B - discrimination (validation)
    min_roc_auc: float = 0.70
    min_ks: float = 0.20
    # Gate C - calibration (validation)
    max_ece: float = 0.05
    calibration_slope_range: tuple = (0.8, 1.25)
    max_abs_calibration_intercept: float = 0.20
    # Gate D - stability / robustness
    max_score_psi_internal: float = 0.10
    max_score_psi_target: float = 0.25
    max_feature_csi_target: float = 0.25
    min_segment_n: int = 200
    max_segment_ece: float = 0.10
    # Gate E - deployment reliability
    consistency_atol: float = 1e-12


@dataclass
class GateResult:
    gate: str
    status: str
    checks: list = field(default_factory=list)

    def add(self, name: str, ok: bool | None, value=None, limit=None):
        self.checks.append({"check": name, "result": NOT_VERIFIED if ok is None else (PASS if ok else FAIL), "value": value, "limit": limit})

    def finalize(self) -> "GateResult":
        results = [c["result"] for c in self.checks]
        self.status = FAIL if FAIL in results else (NOT_VERIFIED if NOT_VERIFIED in results or not results else PASS)
        return self


def _f(x):
    return None if x is None else float(x)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ Gate A
def gate_a_data_quality(split, bundle: ModelBundle, test_access_log: Path | None) -> GateResult:
    g = GateResult("A_data_quality", "")
    try:
        assert_disjoint(split.frames)
        g.add("splits are disjoint (no id in two splits)", True)
    except AssertionError as e:
        g.add("splits are disjoint (no id in two splits)", False, str(e))
    for name, f in split.frames.items():
        g.add(f"schema/domain validation: {name}", validate_frame(f).passed)
    g.add("bundle feature schema == canonical schema", list(bundle.features) == list(config.RAW_FEATURES), bundle.features)
    bm = bundle.metadata.get("split_manifest", {}).get("splits", {})
    same = bool(bm) and all(bm[k]["content_sha256"] == split.manifest["splits"][k]["content_sha256"] for k in split.manifest["splits"])
    g.add("bundle was trained on the verified split manifest", same)
    if test_access_log and Path(test_access_log).exists():
        purposes = [json.loads(l)["purpose"] for l in Path(test_access_log).read_text().splitlines() if l.strip()]
        g.add("locked test opened exactly once for evaluation", purposes.count("final_evaluation") == 1, purposes)
        g.add("no disallowed test-set purposes", set(purposes) <= {"final_evaluation", "descriptive_stability"}, purposes)
    else:
        g.add("locked test access log present", None)
    return g.finalize()


# ------------------------------------------------------------------ Gate B / C
def _validation_scores(bundle: ModelBundle, va: pd.DataFrame):
    out = bundle.predict_frame(va)
    return va[config.TARGET].to_numpy(), out["probability_churn"].to_numpy()


def gate_b_discrimination(y, p, policy: DeploymentPolicy, seed: int = 0) -> GateResult:
    g = GateResult("B_discrimination", "")
    m = full_report(y, p, 0.5)
    ci = bootstrap_ci(y, p, roc_auc_score, n_boot=300, seed=seed)
    g.add("ROC-AUC >= policy minimum", m["roc_auc"] >= policy.min_roc_auc, _f(m["roc_auc"]), policy.min_roc_auc)
    g.add("AUC 95% CI lower bound > 0.5 (beats random/Dummy baseline)", ci["ci_low"] > 0.5, _f(ci["ci_low"]), 0.5)
    g.add("Gini > 0", m["gini"] > 0, _f(m["gini"]), 0.0)
    g.add("KS >= policy minimum", m["ks"] >= policy.min_ks, _f(m["ks"]), policy.min_ks)
    g.add("PR-AUC > prevalence (beats no-skill baseline)", m["pr_auc"] > m["prevalence"], _f(m["pr_auc"]), _f(m["prevalence"]))
    return g.finalize()


def gate_c_calibration(y, p, policy: DeploymentPolicy) -> GateResult:
    g = GateResult("C_calibration", "")
    m = full_report(y, p, 0.5)
    base_brier = m["prevalence"] * (1 - m["prevalence"])  # Brier of the constant-prevalence predictor
    lo, hi = policy.calibration_slope_range
    g.add("ECE <= policy maximum", m["ece"] <= policy.max_ece, _f(m["ece"]), policy.max_ece)
    g.add("Brier < no-skill (prevalence) Brier", m["brier"] < base_brier, _f(m["brier"]), _f(base_brier))
    g.add("calibration slope within range", lo <= m["calibration_slope"] <= hi, _f(m["calibration_slope"]), list(policy.calibration_slope_range))
    g.add("|calibration intercept| <= max", abs(m["calibration_intercept"]) <= policy.max_abs_calibration_intercept, _f(m["calibration_intercept"]), policy.max_abs_calibration_intercept)
    return g.finalize()


# ------------------------------------------------------------------ Gate D
def gate_d_stability(bundle: ModelBundle, tr: pd.DataFrame, va: pd.DataFrame, policy: DeploymentPolicy,
                     target: pd.DataFrame | None = None, target_label: str = "target population",
                     target_required: bool = True) -> GateResult:
    """``target_required=False`` is used for the in-distribution scope, whose
    population evidence is the internal validation split itself."""
    g = GateResult("D_stability_robustness", "")
    ref_score = bundle.predict_frame(tr)["probability_churn"].to_numpy()
    va_score = bundle.predict_frame(va)["probability_churn"].to_numpy()
    mon = StabilityMonitor(config.RAW_FEATURES, moderate=0.10, major=policy.max_feature_csi_target).fit(tr, ref_score)
    rep = mon.report(va, va_score).set_index("variable")
    psi_int = float(rep.loc["__score__", "value"])
    g.add("score PSI validation vs train <= max (internal stability)", psi_int <= policy.max_score_psi_internal, psi_int, policy.max_score_psi_internal)
    seg = segment_table(va.assign(_p=va_score), config.TARGET, "_p", bundle.threshold, min_n=policy.min_segment_n)
    big = seg[~seg["small_sample"]]
    worst_auc = float(big["roc_auc"].min()) if big["roc_auc"].notna().any() else None
    worst_ece = float(big["ece"].max()) if big["ece"].notna().any() else None  # no adequately sized segment -> not verified
    g.add("every segment (n >= min) has AUC > 0.5", None if worst_auc is None else worst_auc > 0.5, worst_auc, 0.5)
    g.add("every segment (n >= min) has ECE <= max", None if worst_ece is None else worst_ece <= policy.max_segment_ece, worst_ece, policy.max_segment_ece)
    probe = va.head(20).copy()
    probe.loc[probe.index[0], "support_calls"] = np.nan
    try:
        bundle.predict_frame(probe)
        g.add("missing input is rejected loudly in strict mode", False)
    except InferenceInputError:
        g.add("missing input is rejected loudly in strict mode", True)
    if target is None:
        if target_required:
            g.add(f"{target_label}: distribution evidence", None, "no sample of the target population supplied")
    else:
        t_score = bundle.predict_frame(target)["probability_churn"].to_numpy()
        trep = mon.report(target, t_score).set_index("variable")
        t_psi = float(trep.loc["__score__", "value"])
        worst_csi = float(trep.drop("__score__")["value"].max())
        g.add(f"{target_label}: score PSI <= max", t_psi <= policy.max_score_psi_target, t_psi, policy.max_score_psi_target)
        g.add(f"{target_label}: max feature CSI <= max", worst_csi <= policy.max_feature_csi_target, worst_csi, policy.max_feature_csi_target)
        if config.TARGET in target:
            tm = full_report(target[config.TARGET].to_numpy(), t_score, bundle.threshold)
            g.add(f"{target_label}: ROC-AUC >= policy minimum (labels available)", tm["roc_auc"] >= policy.min_roc_auc, _f(tm["roc_auc"]), policy.min_roc_auc)
            g.add(f"{target_label}: ECE <= policy maximum (labels available)", tm["ece"] <= policy.max_ece, _f(tm["ece"]), policy.max_ece)
    return g.finalize()


# ------------------------------------------------------------------ Gate E
def gate_e_deployment(bundle_path: Path, expected_sha256: str | None, va: pd.DataFrame, policy: DeploymentPolicy) -> GateResult:
    g = GateResult("E_deployment_reliability", "")
    actual = file_sha256(bundle_path)
    g.add("artifact SHA-256 matches the registered checksum", None if expected_sha256 is None else actual == expected_sha256, actual, expected_sha256)
    b1 = ModelBundle.load(bundle_path)
    b2 = ModelBundle.load(bundle_path)
    sample = va.head(500)
    p1 = b1.predict_frame(sample)["probability_churn"].to_numpy()
    p2 = b2.predict_frame(sample)["probability_churn"].to_numpy()
    g.add("offline/online (reload) predictions identical", float(np.max(np.abs(p1 - p2))) <= policy.consistency_atol, float(np.max(np.abs(p1 - p2))), policy.consistency_atol)
    raw = b1.pipeline.predict_proba(sample[config.RAW_FEATURES])[:, list(b1.pipeline.classes_).index(1)]
    g.add("preprocessing+model serialized consistently (raw prob equals pipeline output)", bool(np.allclose(raw, b1.predict_frame(sample)["probability_churn_raw"])), None)
    g.add("calibrator serialized with declared method", b1.calibrator.method == b1.metadata.get("calibration", b1.calibrator.method), b1.calibrator.method)
    g.add("probabilities in [0, 1]", bool(((p1 >= 0) & (p1 <= 1)).all()))
    try:
        b1.predict_frame(sample.drop(columns=["age"]))
        g.add("invalid input raises (no silent default)", False)
    except InferenceInputError:
        g.add("invalid input raises (no silent default)", True)
    return g.finalize()


# ------------------------------------------------------------------ Gate F
def gate_f_human(approval: dict | None, audit_events: list[str], has_rollback_target: bool | None) -> GateResult:
    g = GateResult("F_human_approval", "")
    reviewer = (approval or {}).get("reviewer", "")
    real = bool(approval) and not any(tok and tok in reviewer.lower() for tok in PLACEHOLDER_REVIEWERS[:-1]) and reviewer.strip() != ""
    g.add("explicit approval by a named human reviewer", real, reviewer or None)
    g.add("audit trail records gate decision and approval", {"gate_decision"} <= set(audit_events) and (not approval or "approved" in audit_events), sorted(set(audit_events)))
    g.add("rollback target available (or explicitly first champion)", has_rollback_target, has_rollback_target)
    return g.finalize()


# ------------------------------------------------------------------ decision
def decide(gates: dict[str, GateResult]) -> dict:
    status = {k: v.status for k, v in gates.items()}
    selection = all(status.get(k) == PASS for k in ("B_discrimination", "C_calibration"))
    non_human = [v for k, v in status.items() if k != "F_human_approval"]
    if FAIL in non_human:
        deploy = "BLOCKED"            # evidence shows a violated requirement
    elif NOT_VERIFIED in non_human:
        deploy = "NOT_VERIFIED"       # required evidence is missing for this scope
    elif status.get("F_human_approval") != PASS:
        deploy = "PENDING_HUMAN_APPROVAL"
    else:
        deploy = "ELIGIBLE"
    return {"selection_eligible": selection, "deployment_eligibility": deploy, "gate_status": status}


def to_dict(gates: dict[str, GateResult]) -> dict:
    return {k: asdict(v) for k, v in gates.items()}
