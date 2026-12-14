# Release Readiness Checklist — V2

| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | All CRITICAL / HIGH audit findings resolved | ✅ (0 CRITICAL; F-01 HIGH fixed) | `FINAL_INDEPENDENT_AUDIT.md` (remediation section) |
| 2 | MEDIUM findings fixed or disclosed | ✅ | same |
| 3 | Test suites pass locally | ✅ 112 passed, 0 failed, 0 skipped | `TEST_AND_VALIDATION_REPORT.md` |
| 4 | No secrets / tokens / private keys added | ✅ (audit scan); legacy dev defaults remain and are disclosed (L12) | audit F-17 |
| 5 | No datasets committed | ✅ `churn_v2/data/`, `churn_v2/artifacts/`, `churn_v2/mlruns/`, `*.joblib` git-ignored | `.gitignore` |
| 6 | No absolute local paths in V2 files | ✅ (pre-existing `/home/mlops` paths in legacy `train.sh`, `eval.sh`, `preprocess.ipynb` are unchanged V1 content) | audit §8 |
| 7 | Licence and attribution preserved | ✅ Apache-2.0 `LICENSE`; history intact (no rewrite, no force push) | `git log v1-baseline-audit..HEAD` |
| 8 | Every published metric is traceable to a committed result file | ✅ | `docs/v2/results/` (CSVs now tracked) |
| 9 | Over-claims removed (infra not executed, simulated volumes, in-process latency, not credit scoring, Kaggle AUC artefact, AI assistance) | ✅ | README V2 section, `KNOWN_LIMITATIONS.md`, CV files |
| 10 | Docker images build | ✅ in GitHub Actions on PR #16: serving-api, serving-ui and data-simulator built (no push); ⚠️ not run locally (Docker daemon unavailable); full stack not executed | PR #16 checks |
| 11 | GitHub Actions pass | ✅ 11/12 checks pass (tests, lint, builds, Trivy image and filesystem scans); ❌ GitHub code-scanning "Trivy" check reports dependency CVEs that are **pre-existing on `main`** (identical alert counts), not introduced by this PR | PR #16; `FINAL_RELEASE_VALIDATION_REPORT.md` §E |
| 12 | Image publishing requires manual dispatch or a `v*` tag | ✅ in YAML | `.github/workflows/docker-build.yml` |
| 13 | Owner has reproduced and can explain each CV claim | ☐ Owner action | `CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md` §3 |

## Release recommendation

**Fit to publish as a methodology / portfolio project**, with items 10, 11 and 13 explicitly open. It is not production-ready: the serving security gaps are listed in L16, and the infrastructure was not executed.

## Proposed push / merge plan (requires owner approval — nothing has been pushed)

1. `git push alan feature/advanced-data-science-v2`. This pushes the branch only. Workflows trigger on pushes to `main` / `develop` and on PRs to `main`, so a plain branch push should not start CI.
2. Open a PR `feature/advanced-data-science-v2 → main` on `alantrungduong/customer-churn-prediction`. This runs CI (lint, tests, build without image push, Trivy). Review the results and fix CI-only failures, e.g. the version pins from F-14.
3. Merge with a merge commit (preserves history). No force push.
4. Optional: tag `v2.0.0` **only if** you want the image-publish workflow to push images to GHCR. Otherwise skip tagging, or create a GitHub release without pushing images.
5. Do not push to the team remote (`origin`) without the team's agreement.

## Proposed release notes (v2.0.0)

> V2 adds a leakage-safe data-science layer (`churn_v2`): verified datasets and split manifests, statistical EDA, feature selection, Optuna HPO, calibration, cost-based thresholds, SHAP, fairness diagnostics, PSI/CSI monitoring, stress tests, simulation-based backtesting and a blocking promotion gate with rollback. It also fixes the audited V1 defects: test-set early stopping, train/eval overlap, training-F1 champion selection, `max(p, 1−p)` probabilities, silent batch fallbacks and drift-endpoint path traversal. Headline results: on simulated data with known truth, the selected model reaches the Bayes-optimal AUC (0.667) with probabilities within 0.013 of the true values. On the public Kaggle data, the in-distribution AUC ≈ 1.0 is shown to be an artefact of rule-based labels, and monitoring detects the external distribution shift (score PSI 1.21) that drops AUC to 0.658. Infrastructure was not executed in this release; see `docs/v2/KNOWN_LIMITATIONS.md`. V2 was developed with AI assistance.
