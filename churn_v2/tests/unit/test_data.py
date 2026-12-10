import numpy as np
import pandas as pd
import pytest

from churn_v2 import config
from churn_v2.data.sources import SIM_SIGNAL_FEATURES, generate_simulated, true_churn_probability
from churn_v2.data.splits import TestSetGuard, assert_disjoint, load_split, save_split, stratified_split
from churn_v2.data.validation import validate_frame


def test_simulator_is_deterministic_and_matches_true_probability():
    a, b = generate_simulated(500, seed=3), generate_simulated(500, seed=3)
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_allclose(a["p_true"], true_churn_probability(a))
    assert a["p_true"].between(0.05, 0.95).all()


def test_noise_features_do_not_enter_true_probability():
    df = generate_simulated(300, seed=1)
    shuffled = df.copy()
    for c in set(config.RAW_FEATURES) - set(SIM_SIGNAL_FEATURES):
        shuffled[c] = np.random.default_rng(0).permutation(shuffled[c].to_numpy())
    np.testing.assert_allclose(true_churn_probability(df), true_churn_probability(shuffled))


def test_validation_flags_schema_and_domain_errors(sim_df):
    assert validate_frame(sim_df).passed
    bad = sim_df.copy()
    bad.loc[0, "age"] = -5
    bad.loc[1, "contract_length"] = "Weekly"
    bad.loc[2, config.TARGET] = 2
    rep = validate_frame(bad)
    assert not rep.passed
    assert any("age" in e for e in rep.errors)
    assert any("contract_length" in e for e in rep.errors)
    assert any("target" in e for e in rep.errors)
    assert not validate_frame(sim_df.drop(columns=["age"])).passed


def test_split_is_disjoint_stratified_and_complete(sim_df, sim_split):
    frames = sim_split.frames
    assert sum(len(f) for f in frames.values()) == len(sim_df)
    assert_disjoint(frames)
    prev = sim_df[config.TARGET].mean()
    for f in frames.values():
        assert abs(f[config.TARGET].mean() - prev) < 0.03
    ratios = {k: len(v) / len(sim_df) for k, v in frames.items()}
    assert ratios == pytest.approx({"train": 0.60, "validation": 0.15, "calibration": 0.10, "test": 0.15}, abs=0.01)


def test_split_is_deterministic(sim_df):
    a = stratified_split(sim_df, seed=5)
    b = stratified_split(sim_df, seed=5)
    assert a.manifest == b.manifest
    c = stratified_split(sim_df, seed=6)
    assert a.manifest["splits"]["test"]["ids_sha256"] != c.manifest["splits"]["test"]["ids_sha256"]


def test_overlap_assertion_detects_leakage(sim_split):
    leaky = dict(sim_split.frames)
    leaky["test"] = pd.concat([leaky["test"], leaky["train"].head(1)])
    with pytest.raises(AssertionError):
        assert_disjoint(leaky)


def test_duplicate_ids_rejected(sim_df):
    with pytest.raises(ValueError):
        stratified_split(pd.concat([sim_df, sim_df.head(3)]))


def test_manifest_roundtrip_detects_tampering(sim_split, tmp_path):
    save_split(sim_split, tmp_path)
    loaded = load_split(tmp_path)
    assert loaded.manifest == sim_split.manifest
    t = pd.read_parquet(tmp_path / "test.parquet")
    t.loc[0, "age"] += 1
    t.to_parquet(tmp_path / "test.parquet", index=False)
    with pytest.raises(ValueError):
        load_split(tmp_path)


def test_locked_test_guard_blocks_non_final_use(sim_split, tmp_path):
    guard = TestSetGuard(sim_split["test"], tmp_path / "access.jsonl")
    for purpose in ("hpo", "feature_selection", "threshold_selection", "calibration"):
        with pytest.raises(PermissionError):
            guard.open(purpose)
    assert len(guard.open("final_evaluation")) == len(sim_split["test"])
    assert guard.accesses == ["final_evaluation"]
