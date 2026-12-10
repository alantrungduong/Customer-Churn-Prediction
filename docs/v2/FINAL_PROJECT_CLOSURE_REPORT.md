# Final Project Closure Report — Customer Churn Prediction V2

2026-12-10. The data-science scope is closed. This phase covered infrastructure validation, dependency security, repository quality and release readiness. **No PR has been merged.**

## 1. Executive summary

- **V2 (PR #16):** results, protocol, locked test, Gates A–F, the BLOCKED external status and the approval history are unchanged. 112 automated tests pass. CI is green except a code-scanning check whose alerts are pre-existing on `main`.
- **Dependency security (PR #17, stacked on #16):** code-scanning alerts on the remediated branch fell from **898 to 45** (critical 56 → 3, high 377 → 9). This was achieved by removing unused runtime packages and upgrading to fixed versions. No CVE was suppressed. The serving image, UI image and simulator image build in CI, and all CI workflows pass on the branch.
- **Infrastructure:** the full containerized stack and the 16-step end-to-end smoke test are **BLOCKED**. Docker Desktop is not running, the WSL2 distros are stopped, only 1.7 GB of RAM was free, and the disks are 97% full. Integration pieces that do not need Docker were validated in-process, including a local Feast run.
- **Recommendation:** PR #16 **READY_FOR_MERGE_WITH_DOCUMENTED_LIMITATIONS**. PR #17: hold until the containerized checks in §4 pass (rationale in §12).

## 2. Final scientific validation (unchanged; re-verified in the previous phase)

| Result | Value | Source |
|---|---|---|
| Synthetic locked test (LR) | ROC-AUC 0.6668 [0.658, 0.675]; finite-sample Bayes reference 0.6674; paired difference −0.0007 (not significant) | `results/simulated/final_results.json`, `results/metric_verification.json` |
| Calibration (synthetic) | ECE 0.009 (noise floor 0.0072); mean \|p̂ − p_true\| 0.013 [0.0130, 0.0133] | same |
| Feature selection (synthetic) | L1 recovers 5/5 signal features, Jaccard 1.00 | `results/simulated/stage_features.csv` |
| External shift (Kaggle) | AUC 0.658, ECE 0.495, score PSI 1.21 → deployment **BLOCKED** | `results/kaggle/final_results.json`, `deployment_review.json` |
| Negative results kept | resampling did not help; calibration not needed in-distribution; selectors did not beat the full feature set; validation gate missed the external failure | phase reports |

## 3. Automated test results

| Level | Result |
|---|---|
| Unit + in-process integration (PR #16 branch) | **112 passed**, 0 failed, 0 skipped (churn_v2 53 incl. PySpark parity; serving 29; model_pipeline 30) |
| Clean environment (fresh clone + venv from the lock file) | quick start + 49 unit tests passed |
| Serving under the remediated dependencies (PR #17) | 29/29 passed; both final bundles load with identical predictions; an MLflow 3.8.2 model loads with mlflow-skinny 3.18.1 |
| CI, PR #16 | 11/12 pass; code-scanning check fails on pre-existing alerts |
| CI, PR #17 branch (manual dispatch, build only) | CI tests ✓, Security Scan ✓, 3 image builds ✓ (GHCR login skipped) |
| Containerized integration / full-stack E2E | **BLOCKED** (not executed) |

## 4. Full-stack infrastructure results

**Environment check:**
- Docker daemon unreachable (`dockerDesktopLinuxEngine` pipe missing); Compose CLI v5.1.0 present.
- WSL2 distros `docker-desktop`, `Ubuntu`, `Ubuntu-22.04` all Stopped.
- RAM 23.3 GB total, **1.7 GB free** at check time.
- Disk C: 11 GB free, D: 5.9 GB free.

**16-step smoke-test status:**

| # | Step | Status | Evidence |
|---|---|---|---|
| 1 | Controlled ingest (Kafka → Bronze) | BLOCKED | — |
| 2 | Bronze–Silver–Gold | BLOCKED in containers; same logic verified offline in PySpark local mode (parity 8.9e-16) | `spark_pipeline_results.json` |
| 3 | Feature schema validation | PASS (offline) | `validation.py`, Gate A |
| 4 | Feast materialization | PASS locally on SQLite (Feast 0.69); **Redis not exercised** | `security/feast_local_validation.json` (PR #17) |
| 5 | Feast retrieval, online/offline parity | PASS locally (max diff 3.4e-5, 0 categorical mismatches; point-in-time correct) | same |
| 6 | Train per protocol | PASS (offline) | `final_results.json` |
| 7 | Log to MLflow | PASS with a local file store; MLflow server BLOCKED | `governance_run.json` |
| 8 | Register candidate | PASS (local registry) | `deployment_review.json` |
| 9 | Promotion gate | PASS (Gates A–F evaluated; nothing ELIGIBLE without named approval) | same |
| 10 | Serve an approved model | NOT EXECUTED in containers: no model has a real approval, and no test-fixture approval was used for the stack | — |
| 11 | Online inference | PASS in-process (TestClient) | serving tests, benchmark |
| 12 | Batch inference | PASS in-process | same |
| 13 | Prediction logging | PASS in-process | serving tests |
| 14 | Drift report | PASS in-process | serving tests |
| 15 | Monitoring metrics (Prometheus / Grafana / Loki) | BLOCKED | — |
| 16 | Rollback | PASS (local registry; revocation and rollback tested) | `test_deployment_policy.py`, `test_monitoring_governance_serving.py` |

**To unblock:**
1. Start Docker Desktop and the WSL2 backend.
2. Close memory-heavy applications so that at least 12–16 GB is free. This is an estimate, not a measurement.
3. Free at least 20 GB of disk.
4. Run `infra/docker/run.sh`, then repeat steps 1–2, 4–5 (Redis), 7 (MLflow server, after the backup + `mlflow db upgrade` noted in the PR #17 report) and 10–15 against containers.

For step 10, use a clearly labelled **test-fixture approval in an isolated demo scope**, or a real approval that you provide. A test approval is not a production approval.

## 5. Dependency security — before / after

| | Before (main, PR #16) | After (PR #17) |
|---|---|---|
| Alerts | 898 | **45** |
| Critical / High / Medium / Low | 56 / 377 / 323 / 142 | **3 / 9 / 29 / 4** |
| Unique CVEs | 409 | 45 |
| OS-package alerts | 142 | 0 |

Full analysis (unique vs duplicate, direct vs transitive, runtime vs build-time, base image, fixes available) is in `DEPENDENCY_SECURITY_REMEDIATION_REPORT.md` on PR #17.

## 6. Remaining vulnerabilities and limitations

- **`apache-airflow 3.1.5`** (k8s manifest): 42 alerts, including the 3 remaining critical ones. Fixing them needs a minor upgrade with a DB migration; not done.
- **`setuptools 70.3.0`** reported at location `Python` in the serving image: 3 alerts. Most likely the `ensurepip` wheel of the base image; unverified.
- **Docker Airflow base `3.1.1rc1`** is a release candidate.
- **MLflow server upgrade** needs a manual, irreversible `mlflow db upgrade` after a backup.
- **Infrastructure not executed** (§4). Serving security gaps remain: no authentication, no request-body limit, and pickled bundles (L16).
- Data limitations: synthetic / rule-labelled data, no real timestamps (`KNOWN_LIMITATIONS.md`).

## 7. Reproducibility status

| Profile | Status |
|---|---|
| A — Quick Start | **Verified** in a clean clone + fresh venv (lock file) |
| B — Data Science | **Verified** in the project environment (all stages executed); frozen configs; no re-tuning |
| C — Full stack | **BLOCKED** (Docker); prerequisites and resources documented as estimates |

## 8. GitHub

| Item | Value |
|---|---|
| PR #16 | https://github.com/alantrungduong/customer-churn-prediction/pull/16: V2 → `main`, open, mergeable, CI green except the pre-existing code-scanning alerts |
| PR #17 | https://github.com/alantrungduong/customer-churn-prediction/pull/17: security → `feature/advanced-data-science-v2`, open; its CI was run by manual dispatch, all green |
| Not done | no push to `origin`, no force push, no merge, no tag, no image publish |
| Dependabot | 15 open Dependabot PRs on `main` left untouched. Many become obsolete after #17 |

## 9. Final MISA JD coverage

| Status | Items |
|---|---|
| FULLY_VERIFIED (portfolio evidence) | Python, pandas, scikit-learn, XGBoost, EDA, feature engineering, feature selection, LR, RF, gradient boosting, probability & statistics, AUC/Gini, KS, precision/recall, calibration, PSI, leakage prevention, XAI |
| PARTIALLY_VERIFIED | SQL (DuckDB, not Trino); PySpark (local mode); out-of-time validation (simulation only); deployment (in-process + CI image builds); Feature Store (Feast locally on SQLite, not Redis); MLflow (file store, not server); monitoring / governance |
| TRANSFERABLE_EXPERIENCE | model-risk-management practices (gates, validation, risk register) applied to churn |
| BLOCKED | containerized stack (Kafka, Airflow, Trino, Redis, MLflow server, Prometheus / Grafana / Loki) |
| NOT_APPLICABLE / NOT_IMPLEMENTED | credit scoring, scorecard, WoE/IV, PD, reject inference, anomaly detection, semi-supervised learning, graph features |

A portfolio project does not establish degree, years-of-experience or production-experience requirements.

## 10. Verified CV bullets (MISA)

See `CV_DATA_SCIENTIST_MISA.md` (English) and `CV_LATEX_READY.tex`. Every number maps to claims C1–C17 in `VERIFIED_CV_CLAIMS.md`.
- Synthetic results are labelled as such.
- The PR #17 security result is labelled as a pending branch.
- The AI-assistance line is printed on the CV.
- Verbs are "Directed / Defined / Led".
- Personal authorship and production experience are not claimed.

## 11. Exact merge order (owner action)

1. Review and approve **PR #16**. Merge with a merge commit, no squash, so history and attribution are preserved.
2. On PR #17, change the base to `main` (GitHub may do this automatically if the head branch of #16 is deleted). Confirm that the diff contains only the security changes.
3. Run the containerized checks from §4. Before restarting the MLflow server, back up `mysql_data` and run `mlflow db upgrade`.
4. Approve and merge **PR #17** with a merge commit.
5. Then decide on the Dependabot PRs: close the superseded ones, or rebase them.
6. Do not tag `v*` and do not run `docker-build` with `publish=true` unless you decide to publish images.

## 12. Final release recommendation

**READY_FOR_MERGE_WITH_DOCUMENTED_LIMITATIONS**, for PR #16. Its scientific, governance and test evidence is complete. Its limitations — the infrastructure was not executed, and the alerts are pre-existing — are documented, and merging it does not make security worse.

**PR #17** should be merged **after** the containerized validation in §4. It changes runtime images: the MLflow server version and base image, and the Feast version in Airflow. These changes are compatibility-tested in-process and built in CI, but they have not been run in containers. Until that validation happens, PR #17 is NOT_READY_FOR_MERGE.
