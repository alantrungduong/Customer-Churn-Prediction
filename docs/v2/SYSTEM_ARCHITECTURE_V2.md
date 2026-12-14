# System Architecture — V2

```mermaid
flowchart LR
  subgraph Sources
    K[(Kaggle files<br/>SHA-256 verified)]
    S[Simulator<br/>known p_true]
  end
  subgraph Streaming["Streaming & Lakehouse (legacy, config only in V2)"]
    KF[Kafka 3 brokers] --> BR[Iceberg Bronze] --> SV[Silver<br/>dedup + validation] --> GD[Gold features]
    GD --> FE[(Feast offline)] --> RD[(Redis online)]
  end
  subgraph DS["churn_v2 (executed)"]
    P[prepare_data<br/>manifests + splits] --> EDA[EDA / statistics]
    P --> EXP[experiments<br/>CV · HPO · selection · calibration · threshold]
    EXP --> FIN[final<br/>TestSetGuard · external test]
    FIN --> PM[post_model<br/>SHAP · PSI/CSI · stress · backtest]
    FIN --> BUN[[ModelBundle<br/>pipeline + calibrator + threshold + lineage]]
    BUN --> GOV[governance<br/>gate → challenger → approval → champion / rollback]
    GOV --> ML[(MLflow tracking<br/>local file store)]
    SQL[SQL analytics<br/>DuckDB, Trino-compatible]
    SP[PySpark Bronze→Gold<br/>parity-tested]
  end
  subgraph Serving["serving_pipeline (tested offline)"]
    API[FastAPI<br/>/predict · /batch · /by-customer-id] --> LOG[(prediction log<br/>canonical schema + UTC ts)]
    LOG --> DR[/monitor/drift<br/>PSI/CSI + tests/]
    API --> PROM[Prometheus metrics] --> GRAF[Grafana / Loki]
  end
  K --> P
  S --> P
  S --> KF
  BUN --> API
  RD --> API
```

## Components and verification status

| Layer | Component | V2 change | Status |
|---|---|---|---|
| Data | `churn_v2.data` | checksums, validation, manifests, `TestSetGuard` | executed + tested |
| Modelling | `churn_v2.models`, `features`, `evaluation` | fold-safe pipelines, 7 models, Optuna, calibration, thresholds | executed + tested |
| Monitoring | `churn_v2.monitoring` | PSI/CSI, drift report, stress scenarios | executed + tested |
| Governance | `churn_v2.governance` | blocking gate, approval states, audit trail, rollback, MLflow lineage | executed (local registry + MLflow file store) + tested |
| Serving | `serving_pipeline` | bundle adapter, probability semantics, record-level errors, readiness, secure drift endpoint, prediction log | tested offline (29 tests); Docker not built |
| Orchestration | `churn_retraining_dag.py` | validation-metric ranking, disjoint hold-out, challenger-only registration | tested with Airflow stubbed; not run in Airflow |
| Streaming / lakehouse | Kafka, Iceberg, Nessie, Trino, MinIO, Superset | unchanged; simulator no longer feeds V2 scientific datasets | **not executed** (Docker unavailable) |
| Feature store | Feast + Redis | reviewed (see `FEATURE_STORE_VALIDATION_REPORT.md`) | **not executed** |
| Observability | Prometheus / Grafana / Loki | new error counter | config only |
| CI/CD | GitHub Actions | churn_v2 + serving + model tests; image push only on manual/tag | YAML reviewed, not run |

## End-to-end flow (V2 model path)

1. `prepare_data` builds versioned splits.
2. `experiments` selects the model, calibrator and threshold on validation.
3. `final` evaluates once on the locked test (and the external set).
4. The bundle is saved with its lineage.
5. The governance gate registers a challenger; a human approves; the challenger is promoted to champion.
6. Serving loads the bundle via `CHURN_V2_BUNDLE_PATH`.
7. Predictions are logged.
8. `/monitor/drift` compares the logged predictions with the reference.
9. On an alert, a challenger is retrained and goes back through the gate. There is no auto-promotion.
