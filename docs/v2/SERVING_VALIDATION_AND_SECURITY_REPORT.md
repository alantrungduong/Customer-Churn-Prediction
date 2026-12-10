# Serving Validation and Security Report

- **Scope:** `serving_pipeline/` (FastAPI), the legacy trainer/registry scripts and the retraining DAG.
- **Tests:** `serving_pipeline/tests/` (29 tests) and `model_pipeline/src/tests/` (30 tests). Both suites pass locally on Windows with Python 3.11 (verified 2026-12-10).

## 1. Audit defects → fixes

| Defect (audit) | Fix | Verified by |
|---|---|---|
| Batch returned `churn=0` silently on failure | Each record gets `{index, status ok/error, probability_churn, predicted_class, confidence, threshold, error}`, plus batch counts. Valid rows are scored in one vectorised `predict_frame` call | `test_api.py` (one bad record does not affect the others; single `predict_frame` call) |
| `probability = max(p, 1-p)` | API and wrapper return `probability_churn` = calibrated P(churn = 1), plus a separate `confidence`, `predicted_class`, `threshold`, `model_source`, `model_version`. The MLflow fallback refuses legacy-wrapper models | `test_api.py`, `test_load_model.py`, churn_v2 `test_bundle_probability_semantics` |
| Simulator vs API domain mismatch (`Total_Spend ≤ 1000`) | Bounds come from `churn_v2.config.NUMERIC_DOMAINS`; no silent clipping | `test_api.py` (1,200 accepted) |
| Unknown / lower-case categories crashed the encoders | Single normalisation function; unknown levels return 422 | `test_api.py` |
| Wrong registry artifact URI | `runs:/<run_id>/<config.model.name>` | `test_register_model.py` |
| Arbitrary file read via `reference_path` / `current_path` | Parameters removed (400 if supplied). Only configured paths are used. Responses expose file names, not server paths | `test_api.py` (`../`, encoded and absolute inputs) |
| Prediction log vs drift path mismatch; schema-cased names; no timestamp | One `PRODUCTION_LOG_PATH` shared by logger and drift. Canonical feature names, prediction fields, UTC timestamp, optional customer_id. Append-only, header written once | `test_api.py` (log columns + timestamp) |
| Drift via Evidently only, with broken wiring | JSON drift from `churn_v2.monitoring.drift.drift_report` (CSI/PSI, KS/χ² with Bonferroni, score PSI). Evidently HTML is optional (501 if not installed) | `test_api.py` |
| No readiness signal | `/health` (liveness) and `/health/ready` (503 until a model is loaded) | `test_api.py` |
| Test split used for early stopping (legacy trainer) | 64/16/20 split; validation for early stopping; one-hot `Pipeline` fitted on train only | `test_integration_training_pipeline.py` (spy on fit calls) |
| Eval threshold failure did not block | `eval.py` exits 1. The evaluator now **fails closed** when no configured threshold matches a metric | `test_e2e.py`; evaluator change reviewed |
| DAG ranked by training F1, evaluated on training data, set `champion` unconditionally | Ranks by `val_roc_auc`; a `split_holdout` task creates a disjoint validation file (hash on customer_id, overlap asserted); `register_challenger` runs only after evaluation passes, sets alias `challenger` only; promotion is manual (`register_model.py approve --approved-by … && promote`) | `test_retraining_dag.py` (Airflow stubbed) |
| Images pushed to GHCR on every push to main | Push only on manual dispatch or `v*` tags | YAML reviewed (not executed on GitHub) |

## 2. Offline / online consistency

`test_api.py` checks that the probability returned by the API equals `ModelBundle.predict_frame` for the same rows. churn_v2 `test_bundle_serialization_roundtrip` checks that a saved and reloaded bundle produces identical outputs.

## 3. Latency / throughput

Measured with `serving_pipeline/benchmark_serving.py`:
- **Mode:** in-process FastAPI `TestClient`, single process, no network. The time covers request validation, preprocessing, model scoring, calibration, response serialization and the background prediction log.
- **Machine:** Ryzen 5 5500U, Windows 11.
- **Results files:** `docs/v2/results/serving_benchmark_{kaggle,simulated}.json`.

| Bundle | Single request p50 / p95 / p99 (500 requests) | Batch of 1,000 records, median of 5 runs | Records / s (batch) | 1,001-record batch |
|---|---|---|---|---|
| Kaggle (XGBoost) | 26.4 / 31.1 / 34.7 ms | 0.116 s | ≈ 8,600 | rejected with 400 (`MAX_BATCH_SIZE`) |
| Simulated (Logistic Regression) | 23.4 / 30.8 / 36.4 ms | 0.090 s | ≈ 11,000 | rejected with 400 |

These numbers are **not** network latency and **not** multi-worker production throughput. The 1,000-record batch limit is a configured limit (`MAX_BATCH_SIZE`), separate from these measurements.

## 4. Security gaps not addressed (disclosed, audit F-08)

- No authentication or authorization on any endpoint.
- No request-body size limit: `MAX_BATCH_SIZE` is checked only after the JSON body has been parsed, so very large bodies consume memory. A reverse-proxy limit is recommended.
- Some error responses echo exception text, which can reveal internal details. Generic client messages with server-side logging are recommended.
- The bundle is loaded with `joblib.load` (pickle) without an integrity pin. Only load bundles from a trusted, write-protected location, and consider a checksum check.

## 5. Not verified

- Docker image builds and docker-compose runtime (Docker daemon unavailable). The `additional_contexts` build feature requires BuildKit / compose ≥ 2.17.
- GitHub Actions runs (YAML only reviewed and parsed).
- A real Airflow scheduler and a real MLflow server. The DAG was tested with Airflow stubbed; MLflow was tested with a local file store.
- The Feast online path was tested with the feature fetch monkeypatched.
- With several uvicorn worker processes, the in-process log lock is insufficient; use per-worker logs or an external sink.
- The `approved_by` rule is enforced by the CLI, not by MLflow permissions.
- Model behind the existing `@champion` alias: it was trained with the old wrapper, so the hardened service refuses it. Serve a churn_v2 bundle via `CHURN_V2_BUNDLE_PATH`, or retrain and promote.
- The legacy dev credentials in `infra/k8s/*-secret.yaml` are unchanged (they predate V2). Replace them before any non-local use.
