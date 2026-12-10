# Final Release Validation Report — Customer Churn Prediction V2

Release-hardening phase, 2026-12-10. Branch `feature/advanced-data-science-v2` → PR #16 on `alantrungduong/customer-churn-prediction`. **Not merged.**

## A. Implementation status (new since the previous V2 report)

| Area | Change | Evidence |
|---|---|---|
| Governance | Deployment-eligibility policy v2 (Gates A–F) with scope-specific decisions (ELIGIBLE / PENDING_HUMAN_APPROVAL / NOT_VERIFIED / BLOCKED); selection eligibility separated from deployment eligibility; champion revocation with preserved history | `governance/policy.py`, `governance/deployment_review.py`, `promotion.py::revoke_champion`, `results/*/deployment_review.json` |
| Tests | 8 regression tests proving promotion is blocked when gates fail | `tests/unit/test_deployment_policy.py` |
| Metric verification | Bayes reference, ECE binning / noise floor, MAE CI, bootstrap stability re-checked; original results preserved | `pipelines/metric_verification.py`, `results/metric_verification.json` |
| Reproducibility | Profile A quick start (`pipelines/quickstart.py`) tested in a fresh clone and a fresh venv from the lock file; README rewritten into Profiles A / B / C with tested-status labels | README |
| CI safety | `workflow_dispatch` publishes images only with an explicit `publish=true` input | `.github/workflows/docker-build.yml` |
| History | `alan/main` had an unrelated history with an identical tree. It was connected with a tree-preserving `-s ours` merge (no rewrite, no force push), so the PR diff equals the V2 changes | merge commit `4a0a7e5` |
| Docs | Model Card, Model Risk Register (R14–R16), Approval Policy v2, Bayes wording corrected, CV pack updated | `docs/v2/` |

## B. Scientific validation

**Preserved results (unchanged):**
- synthetic locked-test AUC 0.6668, Bayes reference 0.6674, ECE 0.009, MAE vs truth 0.013;
- Kaggle external AUC 0.658 and ECE 0.495; score PSI 1.21;
- L1 recovery 5/5 with Jaccard 1.00;
- imbalance, temporal drift, SQL/Spark parity and serving benchmarks.

**Metric re-verification** (`results/metric_verification.json`):

| Check | Finding | Consequence |
|---|---|---|
| Bayes AUC reference | AUC of `p_true` on the 15,001 test rows = 0.6674 [0.6586, 0.6761]; population value ≈ 0.670 (1M rows); model − reference = −0.0007 [−0.0015, +0.0002]; the model exceeds the reference in 4.8% of bootstrap resamples | It is a **finite-sample reference**, not an absolute bound. Docs that said "ceiling / cannot exceed" were reworded |
| ECE | quantile-10 ECE 0.0093 vs **noise floor** 0.0072 (ECE of perfectly calibrated `p_true` on the same rows); range 0.0055–0.0134 across binning schemes | Most of the measured ECE is estimator noise; the value is now reported with its floor |
| Probability deviation | MAE 0.0132 [0.0130, 0.0133]; RMSE 0.0166; max 0.080 | confirms the reported 0.013 |
| Bootstrap CIs | AUC CI identical to 3 decimals for B = 500 / 2000, stratified / plain | stable |
| Tooling issue found | `bootstrap_ci` casts its first argument to integer labels, so it must not be used for continuous quantities. The first verification draft misused it (MAE came out as 0.56); fixed with a dedicated mean bootstrap. The reported results never used it this way (the only other continuous use passes labels first) | documented in code |

**External-failure analysis.**
- **In-distribution validation:** the Kaggle model is perfect, because it learns the training file's labelling rules.
- **Under external shift:** discrimination degrades (AUC 0.658) and calibration collapses (ECE 0.495). Robustness to population change was never evidenced.
- **Why the v1 gate missed it:** the gate tested *selection* on in-distribution data and had no notion of a target population.
- **Fix:** Gate D now requires target-population evidence per scope.
- **Outcome:** the external scope is **BLOCKED**, and populations without a sample are **NOT_VERIFIED**. Nothing was re-tuned on external or test data. Because no new independent data exists, external eligibility stays BLOCKED.

## C. Test results

| Level | Scope | Result |
|---|---|---|
| Unit | churn_v2 (49), serving (29 incl. API), model_pipeline unit | **all passed** |
| In-process integration | churn_v2 end-to-end lifecycle, SQL parity, **PySpark local-mode parity** (4); model_pipeline offline integration | **passed** (53 / 29 / 30 = **112 total**, 0 failed, 0 skipped) |
| Clean-environment reproduction | fresh clone + fresh venv from the lock file: Profile A + 49 unit tests | **passed** |
| CI (GitHub Actions, PR #16) | churn_v2 + serving tests; model_pipeline tests; offline integration; lint (non-blocking); 3 image builds (no push); Trivy filesystem and image scans | **11 passed** |
| CI — code scanning | GitHub Advanced Security "Trivy" alert check | **failed**: pre-existing dependency CVEs (see §E) |
| Containerized integration | Kafka / Airflow / Trino / Feast / MLflow server, etc. | **BLOCKED** (Docker daemon not running) |
| Full-stack end-to-end (16-step smoke test) | — | **NOT EXECUTED** (blocked) |
| Simulated vs measured workloads | 5,000 events/day = simulator configuration; latency = measured in-process; 1,000 batch = configured limit | labelled in docs |

## D. Infrastructure status

| Service | Status | Evidence |
|---|---|---|
| Docker daemon | **NOT RUNNING** on the dev machine (`npipe dockerDesktopLinuxEngine` not found); Compose CLI v5.1.0 present | `docker version` output |
| Kafka, Airflow, MinIO, Iceberg/Nessie, Trino, MLflow server, Feast, Redis, Prometheus, Grafana, Loki | **BLOCKED / NOT EXECUTED** | — |
| FastAPI service | **Tested in-process** (TestClient, 29 tests, benchmark); image **built in CI** | `serving_benchmark_*.json`, PR #16 |
| MLflow | **Tested with a local file store** (runs with lineage tags) | `governance_run.json` |
| Evidently | optional; HTML route returns 501 when it is not installed; JSON drift uses churn_v2 | serving tests |
| SQL | **DuckDB executed**; Trino not executed | `results/sql/` |
| PySpark | **local mode executed**; no distributed cluster | `spark_pipeline_results.json` |

**To unblock the containerized and full-stack validation:**
1. Start Docker Desktop, with the WSL2 backend.
2. Free disk space: about 15–20 GB is recommended for all images; currently C: has 11 GB free and D: 5.9 GB.
3. Run `infra/docker/run.sh`.
4. Then run the 16-step smoke test: ingest → Bronze/Silver/Gold → schema → Feast materialize/retrieve → train → MLflow → register → gate → serve → online/batch → log → drift → metrics → rollback. Existing volumes must not be deleted.

## E. GitHub status

| Item | Value |
|---|---|
| Remote | `alan` → https://github.com/alantrungduong/customer-churn-prediction (PUBLIC, owner ADMIN) — verified. `origin` (team) untouched |
| Branch | `feature/advanced-data-science-v2` (fast-forward pushes only) |
| PR | **#16** https://github.com/alantrungduong/customer-churn-prediction/pull/16 — open, **not merged** |
| CI | 11/12 checks pass. The code-scanning "Trivy" check fails with dependency CVEs (56 critical / 377 high / 323 medium / 142 low). **The open-alert counts are identical on `main` and on the PR**, so the alerts are pre-existing and not introduced by V2. They come from V1 pins in `serving_pipeline/requirements.txt` (e.g. mlflow 3.8.1, feast 0.58.0, pillow 12.0.0, nltk 3.9.2). V2 changed only numpy / scikit-learn / xgboost pins |
| Side effects | No image pushed (build-only on PRs); no release, no tag. Trivy SARIF uploads update the repository's code-scanning view, which is a standard effect of the existing security workflow |
| Merge readiness | Mergeable from a diff standpoint; waiting on owner approval. The Trivy alert check is red because of pre-existing dependencies |
| Remaining blockers | (1) Docker-based validation; (2) dependency upgrade for the vulnerabilities (separate PR recommended: mlflow / feast must stay aligned with the Airflow and MLflow images); (3) a real named human approval for any deployment |

## F. MISA JD coverage

The full table is in `MISA_JD_FINAL_GAP_ANALYSIS.md`. Summary:

| Status | Items |
|---|---|
| FULLY_VERIFIED (portfolio evidence) | Python, pandas, scikit-learn, XGBoost, EDA, feature engineering, feature selection, LR, RF, gradient boosting, probability & statistics, AUC/Gini, KS, precision/recall, calibration, PSI, leakage prevention, XAI |
| PARTIALLY_VERIFIED | SQL (DuckDB, not Trino); PySpark (local mode); out-of-time validation (simulation only); practical deployment (in-process + CI image build, no running stack); model monitoring / governance (local registry + MLflow file store) |
| TRANSFERABLE_EXPERIENCE | model risk management concepts (gates, validation, risk register) applied to churn, not credit |
| BLOCKED | Feature Store execution (Feast / Redis need Docker) |
| NOT_IMPLEMENTED / NOT_APPLICABLE | credit scoring, scorecard, WoE/IV, PD, reject inference, anomaly detection, semi-supervised learning, graph features |

A portfolio project does not satisfy degree, years-of-experience or production-experience requirements.

## G. CV-ready evidence

The English bullets and their evidence are in `CV_DATA_SCIENTIST_MISA.md`, `VERIFIED_CV_CLAIMS.md` (C1–C16) and the LaTeX version `CV_LATEX_READY.tex`. All synthetic results are labelled. The AI-assistance line is printed. The verbs are "Directed / Defined / Led". Personal authorship is not self-certified (`CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md` §4).

## H. Final release recommendation

**READY_FOR_MERGE_WITH_DOCUMENTED_LIMITATIONS.**

**Reasons:**
- The scientific results are verified and re-checked.
- 0 CRITICAL / HIGH audit findings remain open.
- 112 tests pass locally and all functional CI checks pass.
- No secrets or datasets are committed; history and attribution are preserved; publishing is gated.

**Limitations that must accompany the merge:**
- The containerized / full-stack validation is blocked (Docker).
- The code-scanning check is red because of **pre-existing** dependency vulnerabilities on `main`. These need a dedicated upgrade PR.
- No model is deployment-eligible: the in-distribution scopes await named human approval, and the external population is BLOCKED.

If you require a green code-scanning check or a full-stack run before merging, treat the status as NOT_READY_FOR_MERGE until those two items are done.
