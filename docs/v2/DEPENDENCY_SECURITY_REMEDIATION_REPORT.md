# Dependency Security Remediation Report

- **Branch:** `security/dependency-remediation`, stacked on PR #16.
- **PR:** #17 (base `feature/advanced-data-science-v2`).
- **Merge order:** #16 → #17. Nothing is merged without owner approval.
- **Data source:** GitHub code-scanning alerts produced by the repository's Trivy workflows (fs scan + three image scans). The exports are kept as `docs/v2/security/*_alerts.csv` and `*_summary.json`. The analysis is reproducible with `churn_v2/security/analyze_alerts.py`.

## 1. Baseline (identical on `main` and PR #16 — pre-existing, not introduced by V2)

| Measure | Value |
|---|---|
| Open alerts | **898**: 56 critical / 377 high / 323 medium / 142 low |
| Unique CVEs | **409**: 26 critical / 181 high / 150 medium / 52 low |
| Unique (package, version) pairs | 55 |
| Duplicates | 348 of the 409 CVEs are reported by more than one scan (repo manifest **and** image) |
| Fix available | 898 / 898 alerts |
| By scan | fs 413 · serving-api image 377 · data-simulator image 66 · serving-ui image 42 |
| By manifest (fs) | `serving_pipeline/requirements.txt` 333 (21 critical) · `infra/k8s/airflow/requirements.txt` 49 · `infra/docker/mlflow/mlflow/requirements.txt` 29 · `infra/docker/airflow/requirements.txt` 2 |

**Classification** (`before_classification.csv`):

| Class | Alerts | Unique CVEs | Critical | High |
|---|---|---|---|---|
| Serving runtime — **transitive** | 590 | 295 | 30 | 298 |
| Base image OS packages (openssl, libc, zstd) | 142 | 23 | 0 | 23 |
| Infra manifests — direct (mlflow server, airflow, feast, kafka-python) | 80 | 78 | 14 | 25 |
| Serving runtime — direct (mlflow, feast, gradio, …) | 60 | 30 | 12 | 24 |
| Build-time tooling (pip, setuptools, wheel) | 26 | 10 | 0 | 7 |

**Root cause.** `serving_pipeline/requirements.txt` was a 206-line `pip freeze` of a development environment. It shipped many packages the API never imports (e.g. nltk 3.9.2: 37 CVEs, 8 critical alerts), together with old pins of mlflow 3.8.1, feast 0.58.0, pillow 12.0.0, GitPython, cryptography and PyJWT.

## 2. Remediation (no CVE suppression, no policy change)

| Change | Rationale | Compatibility check |
|---|---|---|
| `requirements.in` with **direct runtime deps only**, compiled to a Linux lock (`uv pip compile … --python-platform x86_64-manylinux_2_28`) | removes unused packages instead of suppressing their CVEs | serving tests 29/29 in a venv built from the new set |
| ML libraries **kept** at training versions: scikit-learn 1.6.1, imbalanced-learn 0.14.2, xgboost 2.1.4, lightgbm 4.7.0, catboost 1.2.10, numpy 2.2.6, pandas 2.3.3 | pickled bundles must load with the same versions | both final bundles load and give identical predictions in the old and new environments (mean P(churn) 0.960339 / 0.562331) |
| `mlflow-skinny==3.18.1` (serving client) + `mlflow==3.18.1` (server) | fixes mlflow CVEs; client and server aligned | a pyfunc model logged with MLflow 3.8.2 loads and predicts correctly with 3.18.1 |
| `feast[redis]==0.69.0` in serving **and** both Airflow manifests | fixes feast CVEs; same version on the materialization and serving sides (Redis key format) | local run of the project's feature repo: `apply` + `materialize` OK; online/offline parity (max diff 3.4e-5 from Float32 storage, 0 categorical mismatches); point-in-time retrieval returns no future values (`security/feast_local_validation.json`). **Redis itself not exercised** |
| Patched transitive floors: pillow ≥ 13, cryptography ≥ 50, PyJWT ≥ 2.14, GitPython ≥ 3.2.1, anyio, protobuf, pyasn1 ≥ 0.6.5, sqlparse ≥ 0.6, fsspec ≥ 2026.6, idna, pygments, urllib3, certifi | explicit fixed versions where the resolver otherwise kept vulnerable ones | covered by the tests above |
| Separate `requirements-ui.txt` for the Gradio UI | the UI does not need model libraries | image built in CI |
| Dockerfiles: `apt-get upgrade`, pip ≥ 26.1.2, setuptools ≥ 84.1, wheel ≥ 0.46.2; gcc / g++ / git removed from runtime images; `pip install -c requirements.txt` for churn_v2 | OS and build-tool CVEs; smaller attack surface | 3 images built in CI (`workflow_dispatch`, `publish=false`; GHCR login skipped) |
| MLflow server base `python:3.11-slim-buster` (EOL) → `python:3.11-slim` + `apt-get upgrade` | buster receives no security updates | **not built** (not part of the CI image matrix; Docker unavailable locally) |
| `kafka-python` 2.0.2 → 2.3.2, `pyspark` 3.5.0 → 3.5.8, `feast` 0.39.1 → 0.69.0 in the k8s Airflow manifest | patch/minor fixes | not executed (k8s not run) |

## 3. Result (after two remediation rounds, scans on `security/dependency-remediation`)

| Measure | Before | Round 1 | **Final** | Change |
|---|---|---|---|---|
| Open alerts | 898 | 85 | **45** | −95.0% |
| Critical | 56 | 3 | **3** | −94.6% |
| High | 377 | 37 | **9** | −97.6% |
| Medium | 323 | 37 | **29** | −91.0% |
| Low | 142 | 8 | **4** | −97.2% |
| Unique CVEs | 409 | 66 | **45** | −89.0% |
| OS package alerts | 142 | 0 | **0** | |
| serving-ui / data-simulator image alerts | 42 / 66 | 0 / 0 | **0 / 0** | |

CI on the remediated branch: CI (lint + churn_v2 + serving + model_pipeline tests) **success**, Security Scan **success**, image builds **success** (no push).

## 4. Remaining vulnerabilities (not fixed — reasons and mitigation)

| Package | Location | Alerts | Why not fixed | Impact | Mitigation |
|---|---|---|---|---|---|
| `apache-airflow 3.1.5` | `infra/k8s/airflow/requirements.txt` | 42 (3 critical, 8 high, 28 medium, 3 low) | Fixes require 3.2.x / 3.3.x, i.e. a minor upgrade with metadata-DB migrations. The version is tied to the `apache/airflow:3.1.5` image tags in the k8s manifests. It cannot be validated without a running cluster | Kubernetes deployment path only. The Docker profile uses a different base (`apache/airflow:3.1.1rc1`, not scanned by fs because it is pinned in the Dockerfile) | Do not expose the k8s Airflow outside a trusted network; schedule a tested Airflow 3.3.x upgrade (image tag + requirements + `airflow db migrate`) |
| `setuptools 70.3.0` | serving-api image, Trivy location `Python` (not a site-packages path) | 3 (1 high) | Most likely the wheel bundled with CPython's `ensurepip` in the base image; **not verified locally** (no Docker). The setuptools installed in site-packages was upgraded to ≥ 84.1 | Likely not loaded at runtime (unverified) | Track the `python:3.11-slim` base updates; optionally delete `ensurepip/_bundled` in the image |
| Docker Airflow base `apache/airflow:3.1.1rc1` | `infra/docker/airflow/Dockerfile` | not scanned | release-candidate base image; upgrading changes the Airflow runtime | not quantified | Move to a stable patched Airflow image together with the k8s upgrade |

## 5. Compatibility notes and operational warnings

- **MLflow server DB migration:** an existing 3.5.x backend database must be migrated once with `mlflow db upgrade <uri>`, after backing up the `mysql_data` volume. The migration is irreversible, so it is **documented, not automated**.
- **MLflow file store:** MLflow 3.18 refuses the file-system tracking backend unless `MLFLOW_ALLOW_FILE_STORE=true` is set. This affects only local file-store usage (e.g. `churn_v2.governance.mlflow_adapter` with a newer MLflow). The stack's server uses MySQL.
- **prometheus-client:** constrained to < 0.25 by feast 0.69. The API uses only `Counter`, `Histogram` and `make_asgi_app`, which are covered by the serving tests.
- **churn_v2 development lock** (`churn_v2/requirements-lock.txt`) still contains mlflow 3.8.2 for reproducing V2 results. It is a development/offline environment and is not part of any image.

## 6. Not yet verified (Docker blocked)

- Rebuilding and running the MLflow server image.
- Feast materialization into **Redis**.
- Airflow DAG execution with feast 0.69.
- The containerized end-to-end smoke test.

These must be run before the security PR is considered fully validated (see `FINAL_PROJECT_CLOSURE_REPORT.md` §D).
