"""Statistical helpers checked against statsmodels / closed forms (audit F-07)."""
import numpy as np
import pandas as pd
import pytest

from churn_v2.analysis.statistics import benjamini_hochberg, holm, wilson_ci
from churn_v2.monitoring.psi import fit_bins, psi

P = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.5])


def test_holm_and_bh_match_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.multitest")
    np.testing.assert_allclose(holm(P), sm.multipletests(P, method="holm")[1])
    np.testing.assert_allclose(benjamini_hochberg(P), sm.multipletests(P, method="fdr_bh")[1])


def test_wilson_matches_statsmodels_and_handles_extremes():
    sm = pytest.importorskip("statsmodels.stats.proportion")
    for k, n in [(5, 20), (0, 50), (50, 50), (300, 1000)]:
        # wilson_ci uses z = 1.96; statsmodels uses z = 1.959964 -> differences ~1e-5
        np.testing.assert_allclose(wilson_ci(k, n), sm.proportion_confint(k, n, method="wilson"), atol=1e-4)


def test_psi_closed_form_value():
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    cur = pd.Series(["a"] * 80 + ["b"] * 20)
    expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert psi(fit_bins(ref), cur)["psi"] == pytest.approx(expected, rel=1e-3)


def test_psi_low_cardinality_numeric_int_vs_float():
    """Regression (audit F-05): int reference vs float current must not land in __OTHER__."""
    ref = pd.Series(np.random.default_rng(0).integers(0, 5, 2000))
    assert psi(fit_bins(ref), ref.astype(float))["psi"] < 1e-9
    shifted = pd.Series(np.random.default_rng(1).integers(2, 7, 2000)).astype(float)
    assert psi(fit_bins(ref), shifted)["psi"] > 0.25
