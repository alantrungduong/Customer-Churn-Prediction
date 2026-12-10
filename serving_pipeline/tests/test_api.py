"""End-to-end API tests against a real (tiny) churn_v2 ModelBundle."""
import numpy as np
import pandas as pd
import pytest

from conftest import row_to_payload

STRUCTURED_FIELDS = {"probability_churn", "predicted_class", "confidence", "threshold", "model_source", "model_version"}


def _bundle_prob(bundle, canonical_rows: pd.DataFrame) -> np.ndarray:
    return bundle.predict_frame(canonical_rows)["probability_churn"].to_numpy()


def _canonical(payload: dict) -> pd.DataFrame:
    from pre_processing import map_schema_to_preprocessing, validate_and_normalise

    return pd.DataFrame([validate_and_normalise(map_schema_to_preprocessing(payload))])


# --------------------------------------------------------------------------- single
def test_single_prediction_structured_response(client, bundle, payload):
    r = client.post("/predict/", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert STRUCTURED_FIELDS <= set(body)
    assert body["model_source"] == "churn_v2_bundle"
    assert body["model_version"].startswith("sha256:")
    assert 0.0 <= body["probability_churn"] <= 1.0
    assert body["threshold"] == 0.5
    assert body["predicted_class"] == int(body["probability_churn"] >= body["threshold"])
    expected_conf = body["probability_churn"] if body["predicted_class"] == 1 else 1 - body["probability_churn"]
    assert body["confidence"] == pytest.approx(expected_conf)
    assert body["probability_churn"] == pytest.approx(_bundle_prob(bundle, _canonical(payload))[0], abs=1e-12)


def test_lowercase_categories_are_normalised(client, payload):
    canonical = client.post("/predict/", json=payload).json()
    lower = dict(payload, Gender="female", Subscription_Type="STANDARD", Contract_Length=" annual ")
    r = client.post("/predict/", json=lower)
    assert r.status_code == 200, r.text
    assert r.json()["probability_churn"] == pytest.approx(canonical["probability_churn"])


@pytest.mark.parametrize("field,value", [("Gender", "Other"), ("Subscription_Type", "Gold"), ("Contract_Length", "Weekly"), ("Gender", 1)])
def test_unknown_category_returns_422(client, payload, field, value):
    r = client.post("/predict/", json=dict(payload, **{field: value}))
    assert r.status_code == 422
    assert "allowed values" in r.text or "must be a string" in r.text


def test_numeric_domain_matches_simulator_and_rejects_out_of_range(client, payload):
    # data-simulator SPEND_PARAMS generates Total_Spend up to 1200: must be accepted
    assert client.post("/predict/", json=dict(payload, Total_Spend=1200.0)).status_code == 200
    # outside churn_v2.config.NUMERIC_DOMAINS: rejected, never clipped
    assert client.post("/predict/", json=dict(payload, Age=150)).status_code == 422
    assert client.post("/predict/", json=dict(payload, Total_Spend=-1)).status_code == 422


def test_by_customer_id_returns_same_fields(client, monkeypatch, bundle, payload):
    from routers import predict as predict_router

    feast_row = pd.DataFrame(
        [
            {
                "customer_id": "C-42",
                "age": 30, "gender": 0, "tenure_months": 39, "usage_frequency": 14, "support_calls": 5,
                "payment_delay_days": 18, "subscription_type": "standard", "contract_length": "Annual",
                "total_spend": 932.0, "last_interaction_days": 17,
            }
        ]
    )
    monkeypatch.setattr(predict_router, "_get_customer_features", lambda cid: feast_row)
    by_id = client.post("/predict/by-customer-id", json={"customer_id": "C-42"})
    single = client.post("/predict/", json=payload)
    assert by_id.status_code == 200, by_id.text
    assert STRUCTURED_FIELDS <= set(by_id.json())
    assert set(by_id.json()) == set(single.json())
    assert by_id.json()["customer_id"] == "C-42"
    # gender 0 decodes to Female and 'standard' normalises to Standard
    assert by_id.json()["probability_churn"] == pytest.approx(single.json()["probability_churn"])


def test_by_customer_id_invalid_feature_store_values_422(client, monkeypatch):
    from routers import predict as predict_router

    bad = pd.DataFrame([{"customer_id": "C-1", "age": 30, "gender": "Male", "tenure_months": 3, "usage_frequency": 4,
                         "support_calls": 1, "payment_delay_days": 2, "subscription_type": "Gold",
                         "contract_length": "Monthly", "total_spend": 100.0, "last_interaction_days": 3}])
    monkeypatch.setattr(predict_router, "_get_customer_features", lambda cid: bad)
    r = client.post("/predict/by-customer-id", json={"customer_id": "C-1"})
    assert r.status_code == 422
    assert "subscription_type" in r.text


# --------------------------------------------------------------------------- batch
def test_batch_record_level_errors_do_not_zero_other_records(client, bundle, payload):
    good2 = dict(payload, Support_Calls=9, Payment_Delay=29, Contract_Length="Monthly")
    records = [payload, dict(payload, Gender="Unknown"), good2, "not-an-object", dict(payload, Age=5)]
    r = client.post("/predict/batch", json=records)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"] == {"total": 5, "succeeded": 2, "failed": 3, "max_batch_size": 1000}
    statuses = [x["status"] for x in body["results"]]
    assert statuses == ["ok", "error", "ok", "error", "error"]
    assert [x["index"] for x in body["results"]] == [0, 1, 2, 3, 4]
    for bad in (body["results"][1], body["results"][3], body["results"][4]):
        assert bad["error"]
        # no substituted prediction for failed records
        assert bad["predicted_class"] is None and bad["probability_churn"] is None
    expected = _bundle_prob(bundle, pd.concat([_canonical(payload), _canonical(good2)], ignore_index=True))
    assert body["results"][0]["probability_churn"] == pytest.approx(expected[0], abs=1e-12)
    assert body["results"][2]["probability_churn"] == pytest.approx(expected[1], abs=1e-12)
    for ok in (body["results"][0], body["results"][2]):
        assert {"predicted_class", "confidence", "threshold"} <= {k for k, v in ok.items() if v is not None}


def test_batch_limit_is_configurable(client, monkeypatch, payload):
    monkeypatch.setenv("MAX_BATCH_SIZE", "2")
    r = client.post("/predict/batch", json=[payload] * 3)
    assert r.status_code == 400
    assert "MAX_BATCH_SIZE=2" in r.json()["detail"]
    assert client.post("/predict/batch", json=[payload] * 2).status_code == 200
    assert client.post("/predict/batch", json=[]).status_code == 400


def test_batch_is_scored_in_one_vectorised_call(client, monkeypatch, payload):
    import load_model

    adapter = load_model.get_model_adapter()
    calls = []
    original = adapter.predict_frame

    def counting(df):
        calls.append(len(df))
        return original(df)

    monkeypatch.setattr(adapter, "predict_frame", counting)
    r = client.post("/predict/batch", json=[payload] * 7)
    assert r.status_code == 200
    assert calls == [7]


def test_offline_online_consistency(client, bundle, sim_data):
    rows = sim_data.iloc[:50]
    r = client.post("/predict/batch", json=[row_to_payload(row) for _, row in rows.iterrows()])
    assert r.status_code == 200
    api_p = np.array([x["probability_churn"] for x in r.json()["results"]])
    offline = bundle.predict_frame(rows)
    np.testing.assert_allclose(api_p, offline["probability_churn"].to_numpy(), atol=1e-12)
    api_cls = np.array([x["predicted_class"] for x in r.json()["results"]])
    np.testing.assert_array_equal(api_cls, offline["predicted_class"].to_numpy())


# --------------------------------------------------------------------------- production log
def test_production_log_columns_and_timestamp(client, env, payload):
    from pre_processing import PRODUCTION_LOG_COLUMNS

    client.post("/predict/", json=dict(payload, customer_id="abc"))
    client.post("/predict/batch", json=[payload, dict(payload, Gender="??"), payload])
    log_path = env / "data" / "production.csv"
    assert log_path.is_file()
    df = pd.read_csv(log_path)
    assert list(df.columns) == PRODUCTION_LOG_COLUMNS
    assert len(df) == 3  # 1 single + 2 valid batch records; the invalid record is not logged
    ts = pd.to_datetime(df["timestamp"], utc=True)
    assert ts.notna().all()
    assert df["timestamp"].str.endswith("+00:00").all()
    assert df.loc[0, "customer_id"] == "abc"
    assert set(df["model_source"]) == {"churn_v2_bundle"}
    assert set(df["endpoint"]) == {"single", "batch"}
    assert df["gender"].tolist() == ["Female"] * 3
    # header written exactly once
    assert log_path.read_text(encoding="utf-8").count("timestamp,") == 1


def test_production_log_rotates_incompatible_legacy_file(client, env, payload):
    log_path = env / "data" / "production.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("Age,Gender,prediction\n30,Female,0\n", encoding="utf-8")
    client.post("/predict/", json=payload)
    df = pd.read_csv(log_path)
    assert "timestamp" in df.columns and len(df) == 1
    assert list(log_path.parent.glob("production.legacy-*.csv"))


# --------------------------------------------------------------------------- drift
@pytest.mark.parametrize(
    "query",
    [
        "reference_path=../../etc/passwd",
        "current_path=..%2F..%2Fsecrets.csv",
        "reference_path=C:%5CWindows%5Cwin.ini",
        "current_path=/etc/shadow&reference_path=../x.csv",
    ],
)
def test_drift_rejects_client_supplied_paths(client, query):
    r = client.get(f"/monitor/drift?{query}")
    assert r.status_code == 400
    assert "not accepted" in r.json()["detail"]


def test_drift_report_uses_configured_files(client, env, bundle, sim_data):
    ref = sim_data.iloc[:1000].copy()
    ref["probability_churn"] = bundle.predict_frame(ref)["probability_churn"].to_numpy()
    (env / "data").mkdir(parents=True, exist_ok=True)
    ref.to_csv(env / "data" / "reference_data.csv", index=False)

    rows = sim_data.iloc[1000:1300]
    assert client.post("/predict/batch", json=[row_to_payload(r) for _, r in rows.iterrows()]).status_code == 200

    r = client.get("/monitor/drift")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] in {"ok", "warning", "alert"}
    assert body["n_reference"] == 1000 and body["n_current"] == 300
    assert {f["feature"] for f in body["features"]} == set(__import__("churn_v2.config", fromlist=["x"]).RAW_FEATURES)
    assert all("p_value_bonferroni" in f and "csi" in f for f in body["features"])
    assert body["score_psi"] is not None  # both files carry probability_churn
    assert body["reference_file"] == "reference_data.csv"  # file name only, no absolute path


def test_drift_missing_reference_is_404(client):
    assert client.get("/monitor/drift").status_code == 404


# --------------------------------------------------------------------------- health
def test_readiness_and_liveness_with_model(client):
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True and ready.json()["model_source"] == "churn_v2_bundle"
    live = client.get("/health/")
    assert live.status_code == 200 and live.json()["model_loaded"] is True


def test_readiness_without_model_is_503(env, monkeypatch):
    import load_model
    import main
    from fastapi.testclient import TestClient

    monkeypatch.delenv("CHURN_V2_BUNDLE_PATH", raising=False)
    monkeypatch.delenv("MODEL_URI", raising=False)
    load_model.reset_model_cache()
    with TestClient(main.app) as c:
        live = c.get("/health/")
        assert live.status_code == 200 and live.json()["model_loaded"] is False
        ready = c.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["ready"] is False and "CHURN_V2_BUNDLE_PATH" in ready.json()["reason"]
        payload = {"Age": 30, "Gender": "Male", "Tenure": 3, "Usage_Frequency": 4, "Support_Calls": 1, "Payment_Delay": 2,
                   "Subscription_Type": "Basic", "Contract_Length": "Monthly", "Total_Spend": 100.0, "Last_Interaction": 3}
        assert c.post("/predict/", json=payload).status_code == 503
        assert c.post("/predict/batch", json=[payload]).status_code == 503
    load_model.reset_model_cache()
