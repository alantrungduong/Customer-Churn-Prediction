# Contribution and AI-Assistance Log

This log separates **who produced what**, so that project-level results are never presented as individual work.

## 1. Legacy implementation (V1) — attribution from git history

| Period | Author (git) | Commits | Main content |
|---|---|---|---|
| 2025-12 → 2026-01 | ThuanNaN (upstream `aio2025-mlops-project01`) | 58 | Project skeleton: MLflow tracker/registry, evaluator, trainer for RF/DT/LR, Feast repository, serving API, Evidently module, EDA notebook, Kubernetes manifests, Prometheus/Grafana/Loki base |
| 2026-03-16 → 17 | HiTranh2504 | 2 | Re-executed the EDA notebook (cell sources unchanged), added the period-split script, changed local paths and the LR config, fixed the model registration URI (later lost in the team repository) |
| 2026-03 → 2026-05 | bappine (team repository `CNM_CHURN_RETURN`) | 17 | XGBoost/LightGBM/CatBoost, Kafka simulator, 4 Airflow DAGs, Iceberg/Nessie/Trino/Superset, Feast customer-id endpoint, Prometheus business metrics, Grafana dashboards, CI workflows, project report |

The upstream licence (`LICENSE`, Apache-2.0) and all history are preserved. V2 does not rewrite history.

## 2. V2 implementation (this branch) — AI-assisted

All V2 code, tests, experiments and documents on `feature/advanced-data-science-v2` were **produced with an AI coding assistant (Claude)**, working under the repository owner's instructions and review:

- `churn_v2/` (package, tests, notebooks, SQL, Spark), `docs/v2/`
- fixes to legacy files: `serving_pipeline/`, `model_pipeline/src/`, `infra/docker/airflow/dags/churn_retraining_dag.py`, `.github/workflows/`

The commits carry a `Co-Authored-By: Claude` trailer.

## 3. Personally verified contributions (to be completed by the repository owner)

Git can show who committed code, but it cannot show who understands and can defend it. Before any item is presented as an individual contribution, the owner should:

1. Read the module and its tests.
2. Reproduce the corresponding result from `REPRODUCIBILITY_GUIDE.md`.
3. Be able to explain the method without notes (see `TECHNICAL_INTERVIEW_GUIDE.md`).

| Item | Reproduced by owner? | Can explain? | Date | Notes |
|---|---|---|---|---|
| Two-track evaluation design and rule-based-label finding | ☐ | ☐ | | |
| Leakage-safe split protocol + TestSetGuard | ☐ | ☐ | | |
| Calibration study | ☐ | ☐ | | |
| PSI/CSI monitoring | ☐ | ☐ | | |
| Promotion gate / governance | ☐ | ☐ | | |
| SQL / PySpark parity | ☐ | ☐ | | |

Until this table is filled in, the CV documents describe V2 work as **project-level work built with AI assistance**, not as solo authorship.

## 4. Five categories that must not be conflated (release-hardening update)

| Category | What belongs here | Evidence | Status |
|---|---|---|---|
| Original team project (V1) | Upstream skeleton (ThuanNaN); streaming, lakehouse, DAGs, CI and report (team member bappine); 2 small commits by HiTranh2504 | git history up to `fa4de5b` | Factual (from git) |
| V2 AI-assisted development under the owner's direction | All of `churn_v2/`, `docs/v2/`, legacy fixes, governance policy v2, CI hardening | commits on `feature/advanced-data-science-v2` with the `Co-Authored-By: Claude` trailer | Factual (from git) |
| Project-level achievements | Results in `docs/v2/results/` (e.g. synthetic AUC 0.667, external-shift detection with PSI 1.21) | result files + tests | Verified as project results |
| Verified individual contributions | Only what git attributes to the owner's account (2 V1 commits). Directing the V2 work is documented by this conversation-driven process, not by authorship | git log | **Not extended by this project** |
| Knowledge and skills personally demonstrated | To be shown by the owner, e.g. explaining methods in interviews or reproducing results from `REPRODUCIBILITY_GUIDE.md` | owner's own records | **Not self-certified here** |

Reproducing and explaining a module demonstrates understanding. It does **not** prove that the owner wrote that module. The CV files therefore use "Directed / Defined / Led" and print the AI-assistance line.
