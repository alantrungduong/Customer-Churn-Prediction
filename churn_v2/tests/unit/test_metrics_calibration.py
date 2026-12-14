import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from churn_v2.evaluation.bootstrap import bootstrap_ci, paired_bootstrap_diff
from churn_v2.evaluation.calibration import ProbabilityCalibrator
from churn_v2.evaluation.metrics import (
    calibration_intercept_slope,
    decile_table,
    expected_calibration_error,
    full_report,
    gini,
    ks_discrimination,
    threshold_metrics,
)
from churn_v2.evaluation.threshold import CostModel, select_threshold

rng = np.random.default_rng(0)
P_TRUE = rng.uniform(0.02, 0.98, 20000)
Y = (rng.random(20000) < P_TRUE).astype(int)


def test_gini_and_ks_definitions():
    assert gini(Y, P_TRUE) == pytest.approx(2 * roc_auc_score(Y, P_TRUE) - 1)
    # KS of a perfect separator is 1, of a random score ~0
    y = np.array([0, 0, 1, 1])
    assert ks_discrimination(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert ks_discrimination(Y, rng.random(len(Y))) < 0.05


def test_threshold_metrics_confusion_counts():
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([0.9, 0.4, 0.6, 0.1, 0.7])
    m = threshold_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 1, 1)
    assert m["specificity"] == 0.5 and m["recall"] == pytest.approx(2 / 3)


def test_calibrated_scores_have_low_ece_and_unit_slope():
    assert expected_calibration_error(Y, P_TRUE) < 0.015
    a, b = calibration_intercept_slope(Y, P_TRUE)
    assert abs(a) < 0.08 and abs(b - 1) < 0.08
    over = np.clip(0.5 + (P_TRUE - 0.5) * 1.8, 0, 1)  # over-confident
    assert expected_calibration_error(Y, over) > 0.05
    assert calibration_intercept_slope(Y, over)[1] < 0.8


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrator_repairs_distorted_probabilities(method):
    distorted = P_TRUE**3  # monotone distortion
    cal = ProbabilityCalibrator(method).fit(distorted[:10000], Y[:10000])
    fixed = cal.transform(distorted[10000:])
    assert expected_calibration_error(Y[10000:], fixed) < expected_calibration_error(Y[10000:], distorted[10000:])
    assert ((fixed >= 0) & (fixed <= 1)).all()
    # calibration is monotone -> ranking (AUC) preserved for sigmoid
    if method == "sigmoid":
        assert roc_auc_score(Y[10000:], fixed) == pytest.approx(roc_auc_score(Y[10000:], distorted[10000:]))


def test_probability_validation_rejects_invalid():
    with pytest.raises(ValueError):
        full_report(np.array([0, 1]), np.array([0.2, 1.3]))


def test_decile_table_gains_monotone():
    t = decile_table(Y, P_TRUE)
    assert len(t) == 10 and t["cum_gain"].is_monotonic_increasing
    assert t["cum_gain"].iloc[-1] == pytest.approx(1.0)
    assert t["lift"].iloc[0] > 1.5


def test_threshold_selection_objectives():
    f1 = select_threshold(Y, P_TRUE, "f1")["threshold"]
    cheap_fn = select_threshold(Y, P_TRUE, "cost", CostModel(cost_fp=1, cost_fn=1))["threshold"]
    costly_fn = select_threshold(Y, P_TRUE, "cost", CostModel(cost_fp=1, cost_fn=9))["threshold"]
    assert costly_fn < cheap_fn  # missing churners is expensive -> lower threshold
    # Bayes-optimal threshold for costs (1, 9) on calibrated scores is 1/(1+9)
    assert costly_fn == pytest.approx(0.1, abs=0.04)
    assert 0 < f1 < 1


def test_bootstrap_ci_contains_estimate_and_paired_diff_sign():
    ci = bootstrap_ci(Y, P_TRUE, roc_auc_score, n_boot=200)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    noisy = np.clip(P_TRUE + rng.normal(0, 0.3, len(P_TRUE)), 0, 1)
    d = paired_bootstrap_diff(Y, noisy, P_TRUE, roc_auc_score, n_boot=200)
    assert d["diff"] > 0 and d["significant"]
