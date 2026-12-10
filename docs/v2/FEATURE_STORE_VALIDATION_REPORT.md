# Feature Store Validation Report (Feast)

**Status: IMPLEMENTED (legacy), NOT EXECUTED in V2.**
- Feast is not installed in the V2 environment, and Redis requires the Docker stack, which was unavailable.
- The validation below is a static review of the code at this commit, plus the serving tests, which monkeypatch the online lookup.

## 1. Current implementation

| Component | File | Notes |
|---|---|---|
| Entity | `data-pipeline/.../feature_repo/churn_entities.py` | `customer`, join key `customer_id` (string) |
| Offline source | `data_sources.py` | `FileSource(processed_churn_data.parquet)`, timestamp `event_timestamp` |
| Feature views | `feature_views.py` | `customer_demographics`, `customer_behavior`, `customer_dashboard_features`, `churn_target`; `ttl=None`; `online=True` |
| Online store | `feature_store.yaml` | Redis, `entity_key_serialization_version: 3` |
| Materialization | `infra/docker/airflow/dags/churn_feature_pipeline_dag.py` | `feast apply` + `materialize-incremental` daily |
| Online retrieval | `serving_pipeline/sample_retrieval.py`, `api/routers/predict.py` (`/predict/by-customer-id`) | `get_online_features` for the 10 model features |

## 2. Static checks

| Check | Result |
|---|---|
| Names of the 10 model features: Feast views vs `churn_v2.config.RAW_FEATURES` vs Gold table | **match** |
| Ratio features (`tenure_age_ratio`, `spend_per_usage`, `support_calls_per_tenure`): Gold DAG formula vs `churn_v2` `FeatureEngineer` | **match** (same `max(·, 1)` guards) |
| Binned features | **mismatch**: Gold uses `spending_group` with edges 0/250/500/750 and labels Low…Very High, and `tenure_group` labels `<1yr`…; churn_v2 uses `spend_group` with edges 300/600/900 and `lt1y`… labels. These bins are **not used by any model**, so there is no training-serving skew today. Any future use must adopt one definition |
| Dtypes | Feast declares numeric features `Float32`; churn_v2 casts to float64 at inference (`ModelBundle.predict_proba_raw`), which is compatible |
| Missing features | The API returns 404 when Feast returns an all-null row (entity not materialized) and never imputes silently. `ModelBundle` strict mode rejects partially missing rows |
| Training–serving consistency | The model consumes the same 10 raw features online (Feast) and offline (parquet). Preprocessing travels inside the bundle |
| Freshness | `ttl=None`: features never expire. Acceptable for a demo, but not for production. Set a TTL that matches the refresh cadence |
| Point-in-time correctness | **Not verified / not applicable.** One snapshot per customer; the Gold `event_timestamp` is the ingestion time of simulated records. V2 training reads files directly instead of `get_historical_features`. No point-in-time claim is made |

## 3. What a full validation would require

1. Install `feast` (the version must match the API container, as noted in the V1 report) and start Redis.
2. Run `feast apply` and `feast materialize`.
3. Fetch online features for a sample of customer ids and compare them to the offline parquet rows (parity test).
4. Build historical training data with `get_historical_features(entity_df with event times)` and assert that no feature timestamp exceeds its entity timestamp.

These steps require the container stack and are listed in `KNOWN_LIMITATIONS.md`.
