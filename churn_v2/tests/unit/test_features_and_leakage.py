"""Leakage-prevention tests: preprocessing, selection and resampling are fitted
only on the rows passed to ``fit``."""
import numpy as np
import pandas as pd
import pytest

from churn_v2 import config
from churn_v2.features.engineering import ENGINEERED_NUMERIC, FeatureEngineer
from churn_v2.features.preprocessing import build_preprocessor
from churn_v2.features.selection import CorrelationFilter, selection_stability
from churn_v2.models.registry import ExperimentSpec, build_pipeline
from churn_v2.models.training import cross_validate_spec, fit_final


def X(df):
    return df[config.RAW_FEATURES]


def test_feature_engineer_is_rowwise(sim_df):
    fe = FeatureEngineer().fit(X(sim_df))
    full = fe.transform(X(sim_df))
    part = fe.transform(X(sim_df).iloc[:50])
    pd.testing.assert_frame_equal(full.iloc[:50], part)
    assert set(ENGINEERED_NUMERIC) <= set(full.columns)
    assert np.isfinite(full[ENGINEERED_NUMERIC].to_numpy()).all()


def test_scaler_statistics_come_from_training_rows_only(sim_split):
    tr, te = X(sim_split["train"]), X(sim_split["test"])
    pre = build_preprocessor(engineered=False, scaler="standard").fit(tr)
    scaler = pre.named_steps["ct"].named_transformers_["num"].named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, tr[config.NUMERIC_FEATURES].mean().to_numpy())
    # fitting on train+test would give different statistics
    both = pd.concat([tr, te])
    assert not np.allclose(scaler.mean_, both[config.NUMERIC_FEATURES].mean().to_numpy())


def test_onehot_handles_unknown_categories_and_no_label_encoding(sim_split):
    pre = build_preprocessor().fit(X(sim_split["train"]))
    names = list(pre.named_steps["ct"].get_feature_names_out())
    assert any(n.startswith("cat__contract_length_") for n in names)  # one-hot columns
    row = X(sim_split["test"]).head(2).copy()
    row["subscription_type"] = "Enterprise"
    out = pre.transform(row)
    sub_cols = [c for c in out.columns if "subscription_type" in c]
    assert (out[sub_cols].to_numpy() == 0).all()


def test_selector_and_sampler_fit_on_training_fold_only(sim_split, monkeypatch):
    """Spy on the rows each fitted step receives: the sampler sees exactly the
    training rows, the selector sees exactly the resampled training rows, and
    predicting on validation rows never refits or resamples."""
    from imblearn.under_sampling import RandomUnderSampler
    from sklearn.feature_selection import SelectKBest

    seen = {}
    orig_sampler = RandomUnderSampler.fit_resample
    orig_select = SelectKBest.fit

    def spy_sampler(self, X_, y_):
        seen.setdefault("sampler_rows", []).append(len(X_))
        out = orig_sampler(self, X_, y_)
        seen.setdefault("resampled_rows", []).append(len(out[0]))
        return out

    def spy_select(self, X_, y_=None, **kw):
        seen.setdefault("selector_rows", []).append(len(X_))
        return orig_select(self, X_, y_, **kw)

    monkeypatch.setattr(RandomUnderSampler, "fit_resample", spy_sampler)
    monkeypatch.setattr(SelectKBest, "fit", spy_select)
    tr, va = sim_split["train"], sim_split["validation"]
    pipe = build_pipeline("logistic_regression", engineered=True, selector="mutual_info", imbalance="random_under")
    pipe.fit(X(tr), tr[config.TARGET])
    assert seen["sampler_rows"] == [len(tr)]
    n_minority = int(min(tr[config.TARGET].sum(), (1 - tr[config.TARGET]).sum()))
    assert seen["resampled_rows"] == [2 * n_minority]
    assert seen["selector_rows"] == seen["resampled_rows"]
    out = pipe.predict_proba(X(va))
    assert len(out) == len(va)
    assert seen["sampler_rows"] == [len(tr)] and seen["selector_rows"] == [2 * n_minority]  # no refit at predict


def test_early_stopping_uses_validation_not_test(sim_split, monkeypatch):
    """fit_final must only receive train + validation; test rows never enter."""
    seen = []
    import lightgbm

    orig = lightgbm.LGBMClassifier.fit

    def spy(self, X_, y_, **kw):
        seen.append(len(kw["eval_set"][0][0]))
        return orig(self, X_, y_, **kw)

    monkeypatch.setattr(lightgbm.LGBMClassifier, "fit", spy)
    tr, va = sim_split["train"], sim_split["validation"]
    fit_final(ExperimentSpec("lightgbm", {"n_estimators": 50}), X(tr), tr[config.TARGET], X(va), va[config.TARGET])
    assert seen == [len(va)]


def test_cv_oof_covers_all_training_rows(sim_split):
    tr = sim_split["train"]
    res = cross_validate_spec(ExperimentSpec("logistic_regression"), X(tr), tr[config.TARGET], n_splits=3)
    assert not np.isnan(res["oof"]).any()
    assert 0.5 < res["cv_auc_mean"] < 0.8


def test_correlation_filter_drops_redundant_feature():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    df = pd.DataFrame({"a": a, "a_copy": a * 2 + 0.001 * rng.normal(size=500), "b": rng.normal(size=500)})
    cf = CorrelationFilter(0.9).fit(df)
    assert cf.support_.sum() == 2 and cf.support_[2]


def test_selection_stability():
    assert selection_stability([{"a", "b"}, {"a", "b"}]) == 1.0
    assert selection_stability([{"a"}, {"b"}]) == 0.0
