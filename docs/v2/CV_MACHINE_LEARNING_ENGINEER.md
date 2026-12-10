# CV — Version C: Machine Learning Engineer

Emphasis: pipelines, serving, governance gate, monitoring, CI, SQL/Spark parity. Every number is traceable to `VERIFIED_CV_CLAIMS.md` (claim IDs in brackets are for the owner; remove them on the CV).

---

**Customer Churn Prediction — ML pipeline, serving and governance hardening (team / portfolio project)** | Python, scikit-learn, XGBoost, FastAPI, MLflow (local store), SQL (DuckDB), PySpark, pytest, GitHub Actions
*Team project; V2 data-science layer built through AI-assisted development under my direction.*

- Directed packaging of preprocessing, model, calibrator, threshold and lineage into one serialized model bundle. Hardened the team's FastAPI service with record-level batch errors, correct P(churn) semantics and a path-traversal fix. In an in-process benchmark: p50 23.4 ms / p95 30.8 ms per request, 1,000-record batch in 0.090 s (median), configured 1,000-record limit enforced with HTTP 400. [C14]
- Led a model-promotion gate design (validation AUC, ECE, data validation, score PSI) in which automation can reach at most "pending human approval". Added approval, promotion, rollback and an append-only audit trail, demonstrated in a scripted run with a file-based registry and MLflow (local store) for 6 candidate models per track. [C12]
- Directed PSI/CSI drift monitoring with KS/χ² tests (Bonferroni). It raised its first alert on day 6 of a 30-day simulated stream (150,000 rows, 5,000/day configured). On an externally shifted file it reported score PSI 1.21 and recommended retraining a challenger rather than auto-promoting. [C4, C5]
- Directed leakage-safe data pipelines: SHA-256-verified sources, stratified splits with content-hash manifests, and a guard that allows one test-set access. Fixed V1 defects including early stopping on the test split and champion selection by training F1. [C15]
- Directed re-implementation of feature engineering in SQL (DuckDB; CTEs and window functions; Trino-compatible) and in a PySpark Bronze/Silver/Gold pipeline (local mode). Both match pandas (max abs diff 0.0 on 264,499 rows; 8.9e-16 on 440,832 rows). [C13]
- Directed the test effort: 49 unit + 4 integration tests (churn_v2), 29 serving tests and 30 model-pipeline tests, all passing locally. Updated GitHub Actions to run them and restricted image publishing to tags or manual dispatch. [test table in VERIFIED_CV_CLAIMS.md; C14]

---

### Owner note (not for the CV)

- **Attribution:** team / portfolio project. The serving service, DAGs and infrastructure configuration were built by the V1 team. All V2 changes were implemented with an AI coding assistant under my direction. Use "Implemented / Built / Hardened" only after completing the checklist in `CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md` §3.
- **Must disclose if asked:** latency is in-process (FastAPI TestClient, no network, single process). 5,000/day is a configured simulation volume and 1,000 records is a configured limit, not production traffic. Docker / Airflow / Trino / Kafka were not executed. MLflow used a local file store. GitHub Actions workflows were reviewed and parsed, not run on GitHub.
- **Known weakness:** the gate passed all 6 Kaggle candidates on validation metrics, although they fail on the external file (AUC 0.658, ECE 0.495). Be ready to explain why and how to fix it (see `TECHNICAL_INTERVIEW_GUIDE.md`, Governance).
