# Final Independent Audit — V2 (`feature/advanced-data-science-v2`)
> **Note (added later):** references marked "[private document]" point to personal career-preparation files that were reviewed in this audit and subsequently removed from the public repository. The technical findings are unchanged.

- **Auditor role:** independent model-risk / senior data-science and security review. The auditor did not write the code under review.
- **Scope:** `git diff v1-baseline-audit HEAD` (5 commits, 192 files). Reviewed: `churn_v2/` (src, tests, sql, spark), `serving_pipeline/`, `model_pipeline/src/`, `infra/docker/airflow/dags/churn_retraining_dag.py`, `.github/`, `docs/v2/*.md`, `docs/v2/[private document]`, `docs/v2/results/**`, and the V2 section of `README.md`.
- **Method:** code reading, re-running the three test suites, and recomputing figures from `docs/v2/results/**`, `churn_v2/data/*` and `churn_v2/artifacts/*`. The long experiment pipelines were **not** re-run, so the HPO/CV results themselves are not independently reproduced. Their internal consistency was checked instead.
- **Date:** 2026-12-10. This file is the only file the auditor added or changed.
- **Concurrent edits:** during the audit another writer was editing `[private document]` and `[private document]`, and adding `[private document]`, `IMPLEMENTATION_PROGRESS.md` and `REQUIREMENTS_TRACEABILITY_MATRIX.md`, all uncommitted. Line references into those files reflect the state when they were read. The last two files were not reviewed.

---

## 1. Summary verdict

**The headline results are sound. The release is blocked by one HIGH finding, which is a packaging defect that is easy to fix.**

- **What I verified independently:**
  - **Simulated track.** I reloaded the bundle and re-scored the locked test split. Test ROC-AUC is 0.66679 against a Bayes AUC of 0.66744 computed from `p_true`. MAE against `p_true` is 0.01316 and ECE is 0.00926. These match `final_results.json` exactly (max |Δp| = 0.0).
  - **Splits.** The train and test splits are disjoint by id.
  - **External file.** The Kaggle external file has no feature-identical rows in common with the development data. 62,995 customer IDs collide numerically, but `age` agrees on only 2.1% of them, so they are different records, as the docs state.
- **Leakage.** I found no path by which test data could influence fitting, HPO, feature selection, resampling, early stopping, calibration fitting or threshold choice:
  - CV, HPO and selectors receive only the training split.
  - Samplers are imblearn pipeline steps.
  - Calibrators are fitted on the calibration split.
  - The threshold is chosen on validation.
- **Validation is reused heavily.** The same validation split serves early stopping (boosting), model selection, calibration-method choice and threshold choice. Validation metrics are therefore optimistic, especially for boosting models. This does not touch the locked-test headline, but it is not disclosed (F-06).
- **Metric implementations are correct.** I checked ECE, KS, Gini, calibration intercept/slope, deciles, Wilson CI, Holm, BH, PSI and the paired bootstrap. Holm, BH and Wilson match `statsmodels` to numerical precision. KS equals `scipy.stats.ks_2samp` on the class-conditional scores.
- **Latent PSI bug.** The PSI code has a type-coercion bug that does not affect the reported results (F-05).
- **Documentation is unusually candid.** Infra that was not executed, simulated volumes, in-process latency, the AI-assisted authorship, the "not credit scoring" scope and the Kaggle AUC ≈ 1.0 artefact are all disclosed correctly.
- **Number checks.** I spot-checked 46 numbers: 40 match exactly or within rounding, and 6 are wrong or overstated (section 3, all LOW impact).
- **Main problems:**
  - **Evidence missing from git (F-01).** About 75 result CSVs cited as sources are git-ignored, so a public clone cannot verify most claims.
  - **Overstated controls.** Some controls are described as mechanically enforced when they are only conventions: `TestSetGuard`, the "data validation" gate check, and the "MLflow registry". See F-02, F-03 and F-04.
  - **Weak tests.** At least one leakage test is tautological (F-07).

---

## 2. Findings

| ID | Severity | Area | Finding | Evidence (file:line / command output) | Recommended fix |
|---|---|---|---|---|---|
| F-01 | **HIGH** | Public-repo safety / verifiability | Most result tables cited as evidence are **not committed**. `.gitignore` ignores `*.csv` and re-includes only top-level `docs/v2/results/*.csv`, so every CSV under `results/kaggle/`, `results/simulated/` and `results/eda/` is untracked. README:3 says "All V2 numbers come from files in `docs/v2/results/`", and README:21/25/26 cite `stage_features.csv`, `stage_imbalance.csv` and `monitoring_stream_daily.csv`, none of which exist in a clone. The numbers are correct locally (verified), but a reader of the repository cannot check them. | `.gitignore:211` (`*.csv`), `:223` (`!docs/v2/results/*.csv`). `git ls-files docs/v2/results` → 33 files, 2 CSVs. `git status --ignored docs/v2/results` lists ~75 ignored CSVs, including all `stage_*.csv`, `hpo_trials_*.csv`, `stress_tests.csv`, `final_deciles_*`, `final_segments_*`, `explain_*`, `eda/*`, `monitoring_stream_daily.csv` and `temporal_backtest.csv`. `grep` finds 43 citations of these files in README/docs. | Add `!docs/v2/results/**/*.csv` (they are small) and commit them. Otherwise, change README:3 and the report headers to say the tables are local-only. |
| F-02 | MEDIUM | Leakage controls / over-claim | `TestSetGuard` is a convention, not an access control. `load_split()` returns the test frame to every stage. `post_model.stage_stability` reads `split["test"]` directly, after `final`, without the guard and without logging. As a result, `test_access_log.jsonl` (1 entry) does **not** record every read. The use is descriptive (PSI/drift on test) and does not feed any model decision, so the headline is unaffected. Two claims are nonetheless false as written: TDL-004 ("accessible only through `TestSetGuard`") and MODEL_EVALUATION_REPORT ("opened exactly once"). | `churn_v2/src/churn_v2/pipelines/post_model.py:125` (`comparisons = {..., "test": split["test"]}`). `data/splits.py:118-127` (load_split loads all splits). `docs/v2/TECHNICAL_DECISION_LOG.md:10`; `docs/v2/MODEL_EVALUATION_REPORT.md:5`; `docs/v2/FINAL_EXPERIMENTAL_REPORT.md:39`. | Either route post-hoc test reads through the guard with a separate purpose (e.g. `post_hoc_reporting`), or have `load_split` exclude `test` unless a guard token is passed. Reword TDL-004 to "by convention; access to the test set for model decisions is logged". |
| F-03 | MEDIUM | Governance / over-claim | The V2 gate's "data validation passed" check is **hard-coded to True**, so it can never fail. No champion comparison is ever passed to `evaluate_gate`. The "MLflow registry" is in fact a JSON `LocalModelRegistry`: `mlflow.register_model` is never called in `churn_v2`. Approval, promotion and rollback were executed **by the same script** with `reviewer="repository-owner (demo)"`. [private document] C12 and the "say instead" line ("MLflow tracking **and registry**") and FINAL_EXPERIMENTAL_REPORT ("named approval") overstate this. | `churn_v2/src/churn_v2/governance/mlflow_adapter.py:64` (`data_validation_passed=True`), `:92`, `:96` (scripted `approve`). `grep register_model churn_v2/src` → no hits. `docs/v2/[private document]:42,63`; `docs/v2/FINAL_EXPERIMENTAL_REPORT.md:27`. | Pass the real `validate_frame(...).passed` result. Pass the current champion's metrics. State "file-based registry mirroring MLflow alias semantics; approval scripted for demonstration". Change the CV wording to "MLflow tracking (local store) + file-based registry". |
| F-04 | MEDIUM | Governance (legacy) | The legacy approval rule is enforced only by the CLI. `ModelRegistry.promote_model` in `model_pipeline/src/mlflow_utils/model_registry.py` can still set `champion` without an `approved_by` tag, and any principal with registry write access can set aliases directly. The DAG itself no longer sets `champion` (verified). The CLI/permission limitation is disclosed, but the library bypass is not. | `model_pipeline/src/mlflow_utils/model_registry.py:297-409` (`promote_model`, sets champion). `register_model.py:20-22` (disclosure, CLI only). `churn_retraining_dag.py:263-318` (challenger only). | Remove `promote_model`, or make it require the approval tag. Restrict MLflow registry write permissions in any shared deployment. |
| F-05 | MEDIUM | Monitoring correctness | PSI type-coercion bug. A numeric reference with ≤ `n_bins` distinct values is binned as *categorical* using string levels. If the current data has a different dtype (int reference vs float current, which happens as soon as a NaN is present), every value maps to `__OTHER__`. PSI then explodes on identical data. This did not affect the reported results: all numeric features have ≥ 11 levels and consistent float dtype. It can affect the serving `/monitor/drift` endpoint (CSV reference, small or low-cardinality columns). | `churn_v2/src/churn_v2/monitoring/psi.py:45-51,68-69`. Reproduced: `fit_bins(pd.Series([0..5]*100))` then `psi(spec, same.astype(float))` → **PSI = 16.62** (expected 0). | For numeric dtypes always use numeric bins (unique-value edges when cardinality is low), or normalise levels with `pd.to_numeric` before `astype(str)`. Add a regression test. |
| F-06 | MEDIUM | Scientific protocol / disclosure | Validation is used for early stopping (`use_best_model`/`best_iteration`), model selection, calibration-method choice and threshold choice. As a result, boosting validation AUCs (used in the selection table and `MODEL_COMPARISON.csv` `tuned_val_auc`) are optimistically biased relative to LR/RF. The f1@opt values in `stage_imbalance.csv` are in-sample threshold optimisations on the same rows. The locked-test numbers are unaffected. The protocol lists these uses, but no report discusses the resulting bias. The simulated selection chose LR anyway, and the Kaggle selection is at the ceiling. | `churn_v2/src/churn_v2/models/training.py:119-149` (early stopping on `X_val`). `pipelines/experiments.py:308-332` (selection on the same validation), `:364-369`, `:374-383`, `:222-225`. | Carve an early-stopping subset out of train (or use inner CV for `n_estimators`). Add a sentence to MODEL_COMPARISON / CLASS_IMBALANCE reports saying validation metrics are selection-biased and only test numbers are unbiased. |
| F-07 | MEDIUM | Tests | `test_selector_and_sampler_fit_on_training_fold_only` does not test what it claims. It asserts `select.scores_.shape[0] == n_features`, which counts **columns**, not rows, so it would pass even if validation rows were used. Its other assertion (`len(predict_proba) == len(va)`) is tautological. TEST_AND_VALIDATION_REPORT cites it as leakage evidence. `test_early_stopping_uses_validation_not_test` only checks that `fit_final` forwards its own `X_val` argument; it does not check what `experiments.py` passes. No tests cover `holm`, `benjamini_hochberg`, `wilson_ci`, `rule_purity` or a numeric PSI value (I verified the first three against statsmodels). | `churn_v2/tests/unit/test_features_and_leakage.py:57-59`, `:62-76`. `docs/v2/TEST_AND_VALIDATION_REPORT.md:64`. | Spy on `fit`/`fit_resample` and assert the number of rows equals the training-fold size (or resampled size). Add a test that runs `stage_*` functions on a tiny split with a sentinel test set that raises on access. Add statistics unit tests against statsmodels. |
| F-08 | MEDIUM | Serving security / disclosure | The "security" report does not disclose that: (a) no endpoint has authentication or authorisation, including `/monitor/drift`; (b) `/predict/batch` accepts `List[Any]`, and the `MAX_BATCH_SIZE` check runs only **after** the whole JSON body is parsed, so there is no request-size limit (memory DoS); (c) 500/404 responses echo raw exception text (`detail=f"Prediction failed: {e}"`; the `FileNotFoundError` message can contain the server path, which contradicts the "server paths are not exposed" statement); (d) `joblib.load` of `CHURN_V2_BUNDLE_PATH` executes arbitrary pickle code and has no integrity pin. Path traversal itself is fixed (verified in code and tests). | `serving_pipeline/api/routers/predict.py:163,187,212,226-227,251`. `serving_pipeline/api/routers/monitor.py:57-58,90-92`. `churn_v2/src/churn_v2/serving/bundle.py:108-113`. `docs/v2/SERVING_VALIDATION_AND_SECURITY_REPORT.md` §4 (none of these items listed). | Add these items to the report's "Not verified / not implemented" list. Enforce a body-size limit at the proxy or with middleware. Return generic error messages and log the details. Optionally verify a SHA-256 of the bundle against its sidecar JSON before loading. |
| F-09 | MEDIUM | Reproducibility / provenance | Both final bundles record `lineage.git.dirty = True` (Kaggle at `a0bba1b`, simulated at `441b074`), so the exact code that produced the results cannot be proven from git. TEST_AND_VALIDATION_REPORT:51 and README:3 say results were "produced by the committed code". Diffing those commits to HEAD under `churn_v2/src` shows only the PSI label change (disclosed) and the new `mlflow_adapter.py`, so material divergence is unlikely but not provable. Runtime dependencies are lower-bound only (`lightgbm>=4.5`, `catboost`, `optuna>=4.0` with 5.1.0 installed, `shap`, `imbalanced-learn`), and there is no lock file. Optuna TPE behaviour can differ across major versions. | `final_bundle.joblib` metadata: `{'commit': 'a0bba1b…', 'dirty': True}` and `{'commit': '441b074…', 'dirty': True}`. `git diff --stat a0bba1b HEAD -- churn_v2/src` → psi.py (3 lines), mlflow_adapter.py (+107). `churn_v2/pyproject.toml` dependencies. | Re-run `final` (or at least re-score) from a clean tree, or reword to "produced by code equivalent to commit X (working tree dirty; diff limited to …)". Commit a lock file (`uv.lock` or `pip freeze`). |
| F-10 | MEDIUM | Authorship over-claim | The CV files are written with first-person action verbs ("Found", "Designed", "Built", "Ran", "Implemented"). Their own rule ([private document] [1], CONTRIBUTION log §3) permits these verbs only after the owner checklist is ticked, and every checklist box is ☐. The paste-ready `[private document]` prints "(team / portfolio project)" but puts the AI-assistance disclosure only in LaTeX **comments**, which will not appear on the rendered CV. | `docs/v2/CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md:34-41` (all ☐). `docs/v2/[private document]:3-5` (comments only), `:10-16` ("Ran", "Designed", "Implemented"). `docs/v2/[private document]:9-14`. | Until the checklist is completed, ship the CV text with "Contributed to / Directed" verbs. Put "V2 implemented with AI assistance" in the printed project line. |
| F-11 | LOW | Statistics | The Holm/BH correction is applied in two separate families: 7 numeric tests and 3 categorical tests. The report says "10 tests per dataset". The conclusions do not change (age Holm p = 0.157 within the 7-test family). | `analysis/statistics.py:284-285,299-300`. `docs/v2/STATISTICAL_ANALYSIS_REPORT.md:13`. | Either pool all 10 p-values, or state "Holm within numeric (7) and categorical (3) families". |
| F-12 | LOW | Doc accuracy | Overstatements in four documents (details in section 3): "boosting … does not exceed [LR]", while CatBoost tuned CV and validation AUC exceed LR; "about 90% receive a score of 1.0", where actually 73.1% are exactly 1.0 and 95.0% are ≥ 0.999; "no strategy improves AUC", while LightGBM+SMOTENC at 12.7% prevalence gains +0.0006; "all models within 0.016 AUC", which includes Dummy (0.5). | `HYPERPARAMETER_OPTIMIZATION_REPORT.md:42`; `MODEL_EVALUATION_REPORT.md:58`; `CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md:37`, `README.md:25`, `FINAL_EXPERIMENTAL_REPORT.md:14`; `FINAL_EXPERIMENTAL_REPORT.md:11`. | Reword: "matches LR within noise"; "~95% of scores ≥ 0.999"; "no strategy materially improves AUC (max +0.0006)"; "all non-dummy models". |
| F-13 | LOW | CV accuracy | "a public 440,832-row churn dataset … 4 rules cover 51.1% of rows": 51.1% was measured on the 264,499-row training split, not on 440,832 rows. Also, rule purity is a descriptive table, not a hypothesis test, as the sentence implies. | `docs/v2/results/eda/kaggle__rule_purity.csv` (computed on the train split; `eda/summary.json` n = 264,499). `[private document]:9`, `[private document]:11`. | "…labelled by deterministic rules (on the 264,499-row training split, 4 rules cover 51.1% of rows at 100% churn)". |
| F-14 | LOW | CI | The `model-pipeline-tests` job installs `scikit-learn==1.8.0`, `xgboost==3.1.2` and `numpy==2.3.5`, but local verification used sklearn 1.6.1 and xgboost 2.1.4, so the 30 legacy tests are unverified on the CI stack. `docker-build.yml` pushes on any `workflow_dispatch` (any branch, anyone with write access) without an environment approval gate. `packages: write` is granted on PR builds as well (harmless for forks, but broader than needed). The workflows were not executed (disclosed). | `.github/workflows/ci.yml:85-87`, `model-tests.yml:42-44`. `.github/workflows/docker-build.yml:30,42`. | Align the CI pins with the tested stack. Add `environment: release` with required reviewers to the push path. Grant `packages: write` only when `PUSH_IMAGES`. |
| F-15 | LOW | Reproducibility | The README "Reproduce" block uses `run_track.sh`, which starts at `hpo` and skips the `baseline`, `features` and `imbalance` stages (their CSVs are not regenerated; `_chosen_feature_engineering` silently defaults to False if `stage_features.csv` is missing). REPRODUCIBILITY_GUIDE §3 is correct. | `churn_v2/run_track.sh:6`; `README.md` Reproduce block; `experiments.py:292-297`. | Use `--stage all` in the README, or point to the guide. |
| F-16 | LOW | Legacy scripts | `set_model_alias.sh` help text advertises `production`, but the CLI accepts only `staging` and `challenger`. | `model_pipeline/src/run_sh/set_model_alias.sh:13`; `register_model.py:110`. | Fix the help text. |
| F-17 | LOW | Credentials | Well-known local-dev defaults `minio/minio123` remain as `setdefault` fallbacks and in `.env.example`/compose. They predate V2 and are disclosed (KNOWN_LIMITATIONS L12). No real secrets, tokens, private keys or absolute local paths were found in V2 files. | `model_pipeline/src/scripts/{train,eval,register_model}.py:~18-36`, `serving_pipeline/.env.example:13`, `docker-compose.yml:20`. | Remove the fallbacks; fail if credentials are unset outside tests. |
| F-18 | INFO | Statistics | The paired bootstrap uses B = 300, makes 5 uncorrected comparisons, and defines "tied" as "CI includes 0" (absence of evidence, not equivalence). This is reasonable for a tie-break rule but should not be described as proving equivalence. The p-value is a CI-inversion approximation (as documented). | `experiments.py:328`; `evaluation/bootstrap.py:194-225`. | Optional: B ≥ 1000, or an equivalence margin. |
| F-19 | INFO | Monitoring design | The drift reference score is the model's **in-sample** training predictions, and `auc_drop` is computed against in-sample training AUC (Kaggle reference AUC = 1.0). For high-capacity models, held-out scores (e.g. calibration split) are a better reference. Stress scenarios share one RNG across closures, so results depend on scenario order. | `post_model.py:122-131`; `monitoring/stress.py:258-275`. | Use calibration-split scores as the reference; seed each scenario independently. |
| F-20 | INFO | Statistics | Cramér's V for 2×2 tables (gender) uses `chi2_contingency` with the default Yates correction, which slightly understates V. | `analysis/statistics.py:294`. | Pass `correction=False` when computing the effect size. |
| F-21 | INFO | Operating point | The cost-optimal threshold on the simulated track flags 99.4% of customers (specificity 0.011). This is correctly derived (Bayes threshold 1/6) and **disclosed** in CLASS_IMBALANCE §5 and [private document] C9. It is not a usable campaign policy without a capacity constraint. | `results/simulated/threshold_choice.json`; `stage_threshold_grid.csv` (thr 0.21: positive_rate 0.9937). | None beyond the existing disclosure; consider adding a capacity-constrained (top-k) policy. |

**Checked and found correct (no finding):**
- **Paired bootstrap.** `paired_bootstrap_diff(y, other, leader)` returns `leader − other` on identical stratified resamples. The CI excludes 0 ⇒ significant.
- **Calibration choice.** The calibrator is fitted on the calibration split and the method is chosen on validation log loss. A "keep `none` unless > 0.001 improvement" rule is reasonable.
- **Boosting with samplers (`fit_final`).** The step-by-step fit keeps the resampled labels. `ImbPipeline(steps)` reuses the already-fitted steps, and samplers are skipped at transform/predict. I verified that `smotenc` + XGBoost early-stops and predicts the correct length with no not-fitted warnings on sklearn 1.6.1 (the pinned `<1.7`).
- **Metrics.** ECE (quantile, weighted |ȳ − p̄|), calibration slope/intercept (unpenalised logistic on logit p), deciles/lift/gains, Wilson, Holm and BH are correct.
- **PSI.** Bins are fixed on the reference, with ±inf outer edges for out-of-range values. Missing values get their own bin and unseen categories go to `__OTHER__`. The eps floor is 1e-4 on both shares. A hand-check gives the expected per-bin contributions.
- **Serving.**
  - `probability_churn` is P(class 1), selected via `classes_.index(1)`. `confidence` is the probability of the predicted class.
  - Batch requests return per-record status, with no defaulting to 0.
  - `/health/ready` returns 503 until a model loads.
  - The MLflow fallback refuses models without `probability_semantics == "positive_class"`.
  - NaN, inf, non-integers and unknown categories are rejected (422). Bool values are accepted as 1/0 (negligible).
- **DAG.** Ranks by `val_roc_auc`, evaluates on a disjoint hash-based hold-out, `register_challenger` runs only on `all_success`, and the DAG never sets `champion`.
- **Licence and history.** `LICENSE` (Apache-2.0) is unchanged. V2 is 5 commits on top of the baseline tag, all carrying a `Co-Authored-By: Claude` trailer. Upstream ThuanNaN history exists in the repository's other refs (`remotes/alan/main`), not in this branch's ancestry; the "history preserved" wording is acceptable.
- **No datasets, joblib files or parquet files are committed.** The largest V2 binaries are figures under 140 KB.

---

## 3. Number verification

"Result value" was read or recomputed from the cited file. ✔ = matches (to the stated rounding); ✘ = mismatch.

| # | Claim | Doc location | Result-file value | Match |
|---|---|---|---|---|
| 1 | Test count 100 = 41 + 29 + 30 | README:15 | pytest: 41 / 29 / 30 passed (section 4) | ✔ |
| 2 | Simulated test ROC-AUC 0.6668 [0.658, 0.675] | README:19, MODEL_EVALUATION:13 | `simulated/final_results.json`: 0.66679, CI 0.6582–0.6754 (recomputed from bundle: 0.666791) | ✔ |
| 3 | Bayes-optimal AUC 0.6674 | README:19 | `bayes_reference.roc_auc` 0.6674; recomputed 0.667444 | ✔ |
| 4 | Brier 0.2254 vs 0.2251 | README:19 | 0.2254 / 0.2251 | ✔ |
| 5 | ECE 0.009; MAE vs p_true 0.013 | README:19 | ECE 0.00926; MAE 0.01316 | ✔ |
| 6 | Simulated test Gini 0.334, KS 0.245 | MODEL_EVALUATION:14-15 | 0.3336 / 0.2449 | ✔ |
| 7 | Test calibration intercept / slope −0.008 / 0.989 | MODEL_EVALUATION:20 | −0.0084 / 0.9887 | ✔ |
| 8 | @0.21 test precision/recall/spec/F1/MCC 0.564/0.999/0.011/0.721/0.064 | MODEL_EVALUATION:22 | 0.5638/0.9988/0.0106/0.7208/0.0644 | ✔ |
| 9 | 10 FNs out of 8,423 churners | MODEL_EVALUATION:68 | recomputed from `final_predictions_test.parquet`: 10 / 8,423 | ✔ |
| 10 | Top-decile lift 1.44; cumulative gain 14.4 / 27.0 / 38.7 / 60.6% | MODEL_EVALUATION:52-54 | `final_deciles_test.csv`: 1.4416; 0.1442 / 0.2702 / 0.3873 / 0.6063 | ✔ |
| 11 | Kaggle external AUC 0.658 [0.655, 0.661] | README:23, MODEL_EVALUATION:31 | 0.65819, CI 0.6551–0.6613 | ✔ |
| 12 | External ECE 0.495, Brier 0.496, log loss 12.80 | MODEL_EVALUATION:34-36 | 0.4952 / 0.4964 / 12.8013 | ✔ |
| 13 | Mean predicted 0.969 vs 0.474 observed | README:23 | 0.9689 / 0.4737 | ✔ |
| 14 | External specificity 0.058; "94% of non-churners flagged" | MODEL_EVALUATION:38,70 | 0.0576 → 94.2% | ✔ |
| 15 | Kaggle internal test AUC CI [0.999999, 1.0] | MODEL_EVALUATION:31 | ci_low 0.999999, ci_high 1.0 | ✔ |
| 16 | "about 90% of customers receive a score of 1.0" | MODEL_EVALUATION:58 | 73.1% exactly 1.0; 95.0% ≥ 0.999 | ✘ (imprecise) |
| 17 | External top-4 decile lift 0.71–0.73 | MODEL_EVALUATION:58 | 0.7342 / 0.7110 / 0.7253 / 0.7294 | ✔ |
| 18 | Score PSI 1.21; support_calls CSI 0.38; payment_delay 0.27 | README:24 | 1.2107 / 0.3811 / 0.2722 | ✔ |
| 19 | 3 moderate CSI: total_spend 0.161, contract 0.109, age 0.105 | [private document]:34 | 0.1609 / 0.1092 / 0.1045 | ✔ |
| 20 | Stream first alert day 6 (2026-02-06), support_calls CSI 0.674 | README:26, DRIFT:60 | `monitoring_stream_daily.csv` row 6: alert, 0.6737 | ✔ |
| 21 | Stream ECE 0.013 → 0.083; age CSI ≤ 0.004 | README:26, DRIFT:68 | 0.0132 → 0.0828; max csi_age 0.0043 | ✔ |
| 22 | Backtest last-5-day ECE rolling 0.024 vs frozen 0.063 | README:27, TEMPORAL:109-110 | 0.02417 / 0.06315 | ✔ |
| 23 | L1 selects exactly 5 signal features, Jaccard 1.00, CV AUC 0.6687 | README:20, FEATURE_SELECTION:30 | `simulated/stage_features.csv` (LR, raw, l1): {contract, payment_delay, support_calls, tenure, usage}, 1.0, 0.66870 | ✔ |
| 24 | MI Jaccard 0.54, CV AUC 0.6644 | FEATURE_SELECTION:28 | 0.5436 / 0.66443 | ✔ |
| 25 | Tree selector misses tenure, AUC 0.6582 | FEATURE_SELECTION:31 | {contract, payment_delay, support_calls, usage}, 0.65819 | ✔ |
| 26 | Kaggle L1: LR 0.9497 / LGBM 0.9709 | FEATURE_SELECTION:47 | 0.94972 / 0.97091 | ✔ |
| 27 | Holm p (age) 0.157, raw 0.052; 10/10 decisions | STATISTICAL:108,115 | `eda/simulated__numeric_tests.csv`: 0.1573 / 0.0524; all signal p_holm ≈ 0, noise ≥ 0.157; χ² gender/sub p_holm 1.0, contract 0 | ✔ (family caveat F-11) |
| 28 | Kaggle support_calls rank-biserial 0.645, Cohen d 1.41 | STATISTICAL:82 | 0.6449 / 1.4140 | ✔ |
| 29 | Cramér's V contract 0.435, gender 0.173, subscription 0.021 | STATISTICAL:92-94 | 0.4346 / 0.1732 / 0.0208 | ✔ |
| 30 | MI age 0.0059 > usage 0.0040 (simulated) | STATISTICAL:119 | 0.0059 / 0.0040 | ✔ |
| 31 | Rule union covers 51.1%, residual churn 11.4% | [private document]:32 | `eda/kaggle__rule_purity.csv`: 0.5111 / 0.1145 (on 264,499-row train split) | ✔ (base mis-stated in CVs, F-13) |
| 32 | Controlled 12.7%: LR Brier 0.1032 → 0.2166; best F1 0.352 | README:25, CLASS_IMBALANCE:87-88 | 0.1032 / 0.2166; f1@opt 0.3522 / 0.3520 | ✔ |
| 33 | SMOTENC lowers LR AUC by 0.014 | CLASS_IMBALANCE:37 | 0.7141 − 0.7004 = 0.0137 | ✔ |
| 34 | "No strategy improves AUC / PR-AUC" | CLASS_IMBALANCE:37, README:25 | LGBM+SMOTENC (12.7%) AUC 0.7124 vs none 0.7118 (+0.0006) | ✘ (minor) |
| 35 | Threshold 0.21: share flagged 99.4%, cost 0.435; 0.5: cost 0.902 | CLASS_IMBALANCE:120-122 | positive_rate 0.9937; expected_cost 0.4354 / 0.9015 | ✔ |
| 36 | Calibration: LR none ll 0.6364, MAE 0.0131; isotonic MAE 0.0189 | MODEL_CALIBRATION:105-107 | 0.6364 / 0.0131 / 0.0189 | ✔ |
| 37 | Kaggle RF slope 2.72 → 1.13; LightGBM 1.61 → 0.92 | MODEL_CALIBRATION:121-122 | 2.7207 → 1.1266; 1.6093 → 0.9164 | ✔ |
| 38 | HPO simulated XGB 0.6591 → 0.6685 (+0.0094), CatBoost 399 s | HPO:157,159 | `stage_hpo.csv`: 0.65914 → 0.66850; 398.6 s | ✔ |
| 39 | "boosting … does not exceed [LR]" after tuning | HPO:42 | CatBoost tuned CV 0.66878 > LR 0.66864; val 0.67666 > 0.67652 | ✘ (within noise) |
| 40 | Paired bootstrap CatBoost − LR CI [−0.00095, 0.00135] | [private document]:175 | `stage_select_paired_bootstrap.csv`: −0.000951 / 0.001349 | ✔ |
| 41 | Stress: prevalence 0.2 → AUC 0.676, ECE 0.329 | MODEL_CALIBRATION:131, STRESS:23 | `simulated/stress_tests.csv`: 0.6761 / 0.3291 | ✔ |
| 42 | Stress: support_calls +2 Kaggle score PSI 0.375, mean pred 0.785 | STRESS:16 | 0.3751 / 0.7853 | ✔ |
| 43 | Serving p50/p95/p99 23.4/30.8/36.4 ms; batch 0.090 s (LR) | [private document]:44 | `serving_benchmark_simulated.json`: 23.38/30.77/36.43; 0.0904 | ✔ |
| 44 | Spark max diff 8.9e-16 on 440,832 rows; 27.95 s vs 1.00 s | [private document]:43 | `spark_pipeline_results.json`: 8.88e-16, 440,832 valid rows, 27.95 / 1.0 | ✔ |
| 45 | Governance: 6 candidates `pending_human_approval`, 17 audit events | [private document]:42 | `governance_run.json`: 6 × pending, 17 events | ✔ (but see F-03) |
| 46 | "Simulated: all models within 0.016 AUC of the ceiling" (7 incl. Dummy) | FINAL_EXPERIMENTAL:11 | Dummy 0.5; non-dummy CV range 0.6526–0.6687 | ✘ (Dummy excluded implicitly) |

Further consistency checks (all ✔):
- Kaggle FE ablation: LR +0.0135, LightGBM −0.000005.
- Fairness DP gaps: Kaggle age 0.560 / gender 0.186; simulated ≤ 0.005.
- Segment AUC range: 0.645 (Quarterly) to 0.682 (18–30); ECE 0.052 for spend 900+ (n = 965).
- LR odds ratio for support_calls: 1.512 per SD.
- Noise-feature permutation drop below 0.00012.
- External/dev ID overlap: 62,995, with age agreement 2.1%.

Mismatches (✘): rows 16, 34, 39 and 46 are listed under F-12. The base-population mis-statement in row 31 (CV files) is F-13. No mismatch changes a headline conclusion.

---

## 4. Test execution results (verbatim summary lines)

```
$ cd churn_v2 && ../.venv/Scripts/python.exe -m pytest tests -q
41 passed, 39 warnings in 44.61s

$ .venv/Scripts/python.exe -m pytest serving_pipeline/tests -q
29 passed, 2 warnings in 1.67s

$ cd model_pipeline && PYTHONPATH=. ../.venv/Scripts/python.exe -m pytest src/tests -q
30 passed, 5 warnings in 15.40s
```

- **Environment:** Python 3.11, scikit-learn 1.6.1, xgboost 2.1.4, lightgbm 4.7.0, catboost 1.2.10, imbalanced-learn 0.14.2, optuna 5.1.0, numpy 2.2.6, pandas 2.3.3.
- **Spark:** the Spark parity test executed (PySpark warnings were emitted); it was not skipped.
- **Warnings:** these are deprecation and convergence notices only, among them the LightGBM `eval_set` deprecation and a ConvergenceWarning in a legacy LR test.
- **Assessment of the tests:** the suites are real and mostly meaningful (manifest tamper detection, guard, PSI edge cases, probability semantics, offline = online, DAG never sets champion, promote preconditions). The exceptions are listed in F-07: one leakage test is tautological, the early-stopping test is weak, and the statistics helpers have no coverage. Infra tests stub Airflow, MLflow and Feast, as disclosed.

---

## 5. Release-readiness opinion

- **Blocked by F-01 (HIGH)**, until the cited result CSVs are committed or the README/report sourcing statements are reworded. For a public portfolio repository whose central promise is "every number is traceable to a committed result file", this must be fixed before release. It is a one-line `.gitignore` change plus a commit.
- **No CRITICAL findings.**
  - No secrets or datasets are exposed.
  - No leakage invalidates a headline number.
  - The simulated locked-test result and the Kaggle external-shift result were reproduced from the saved bundles.
- **Recommended before release (MEDIUM):** fix the over-stated controls and claims in F-02, F-03 and F-10 (wording changes are enough). Disclose F-06 and F-08. Fix the PSI bug in F-05 and the tautological test in F-07. F-04 and F-09 can be documented as known limitations if not fixed.
- **After F-01 is fixed and the MEDIUM wording corrections are made,** V2 is fit to publish as a methodology and portfolio project, within the limitations it already documents.


---

## Maintainer remediation (added after the audit; not part of the independent review)

| Finding | Action | Evidence |
|---|---|---|
| F-01 HIGH | `.gitignore` now keeps `docs/v2/results/**/*.csv`; 78 result CSVs are tracked | `.gitignore:224`, `git ls-files docs/v2/results` |
| F-02 | Post-hoc test read goes through `TestSetGuard("descriptive_stability")` and is logged; TDL-004 and the evaluation report reworded | `post_model.py`, `splits.py`, `results/*/test_access_log.jsonl` |
| F-03 | Gate now receives the real `validate_frame` result and champion metrics when a champion exists; claims reworded as a scripted demo with a file-based registry | `mlflow_adapter.py`; `[private document]` C12; `FINAL_EXPERIMENTAL_REPORT.md` |
| F-04 | Legacy `ModelRegistry.promote_model` raises unless the version has an `approved_by` tag | `model_pipeline/src/mlflow_utils/model_registry.py` |
| F-05 | Numeric dtypes always get numeric bins (midpoint edges for low cardinality); regression test added | `psi.py`; `tests/unit/test_statistics.py` |
| F-06 | Optimism of single-validation reuse disclosed | `EXPERIMENTAL_PROTOCOL.md` §4b; `KNOWN_LIMITATIONS.md` L17 |
| F-07 | Tautological test replaced by row-count spies; statistics tests added | `test_features_and_leakage.py`; `test_statistics.py` |
| F-08 | Security gaps disclosed (no auth, no body limit, exception echo, unpinned pickle) | `SERVING_VALIDATION_AND_SECURITY_REPORT.md` §4; `KNOWN_LIMITATIONS.md` L16 |
| F-09 | Provenance disclosed; stability and governance re-run from a clean tree (identical numbers); lock file added | `FINAL_EXPERIMENTAL_REPORT.md`; `churn_v2/requirements-lock.txt` |
| F-10 | CV verbs changed to "Directed / Led / Defined"; AI-assistance line printed on every CV version, including the LaTeX one | `CV_*.md`, `[private document]` |
| F-11, F-12, F-13, F-15, F-16 | Wording and figures corrected (two test families; CatBoost nominal lead; 73.1% / 95.0% saturation; +0.0006 SMOTENC; non-dummy models; 264,499-row base for 51.1%; README reproduce block; alias help text) | respective files |
| F-14, F-17–F-21 | Not changed (CI pins, legacy dev credentials, bootstrap B, reference-score choice, Yates correction, capacity policy); already disclosed or informational | `KNOWN_LIMITATIONS.md` |

After remediation, all three suites pass: churn_v2 45, serving 29, model_pipeline 30 (104 total).
