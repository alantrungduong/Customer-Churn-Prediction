# Technical Interview Guide — Customer Churn Prediction V2

**How to use this guide.** Each question has three parts:
- **Expected answer:** what a good candidate says, independent of this project.
- **In this project:** where the evidence is (paths relative to the repository root; `churn_v2/…` modules are under `churn_v2/src/churn_v2/`) and the actual numbers from `docs/v2/results/**` or `docs/v2/*.md`.
- **Weakness to be ready for:** the follow-up that exposes a limitation, and an honest answer.

**Ground rules for the interview.**
1. This is a churn classification project on **synthetic** data. It is not credit scoring. Credit relevance is "transferable" (section 27).
2. The Kaggle in-distribution AUC ≈ 1.0 is an artefact of rule-based labels. Never present it as a result.
3. V1 is a team project. V2 was implemented with an AI coding assistant under the owner's direction. If asked, say so plainly (section 28, Q-U5).
4. Latency numbers are in-process. 5,000 rows/day and 1,000 records/request are configured values, not production traffic.

---

## 1. Statistics

**Q1. Why did you use Mann–Whitney U instead of a t-test to compare churners and non-churners?**
- *Expected answer:* The features are bounded, integer-valued and non-normal. A rank test does not assume normality and tests stochastic dominance. Report an effect size (rank-biserial correlation), because with large n every p-value is tiny. Welch's t-test can be a secondary "mean view" because of the CLT.
- *In this project:* `churn_v2/analysis/statistics.py::numeric_target_tests` computes Mann–Whitney (primary), rank-biserial, Welch t and Cohen's d. On the Kaggle training split (n = 264,499), support_calls has rank-biserial 0.645 (large) (`docs/v2/STATISTICAL_ANALYSIS_REPORT.md` §2).
- *Weakness to be ready for:* "Mann–Whitney tests medians." It does not, strictly: it tests whether one distribution tends to give larger values. Only under a pure location shift does it become a median test.

**Q2. You ran 10 tests per dataset. How did you handle multiple testing?**
- *Expected answer:* Control the family-wise error rate with Holm (uniformly more powerful than Bonferroni), or the false discovery rate with Benjamini–Hochberg when many tests are exploratory.
- *In this project:* `statistics.py::holm` and `benjamini_hochberg`. On the simulated track, the noise feature `age` had raw p = 0.052, Holm-adjusted p = 0.157. All 10 decisions matched the ground truth: 0 false positives, 0 false negatives (`STATISTICAL_ANALYSIS_REPORT.md` §3).
- *Weakness to be ready for:* "10/10 is a small sample — could be luck." Correct. It validates the code on one known generator; it is not a power study. A proper check would repeat the simulation over many seeds and report the false-positive rate.

**Q3. Statistical significance vs practical significance — give an example from your data.**
- *Expected answer:* With large n, negligible effects become "significant". Decisions should use effect sizes and confidence intervals.
- *In this project:* On Kaggle, `subscription_type` has Cramér's V = 0.021 with p ≈ 0, and `tenure_months` has rank-biserial −0.058 — both "significant" but negligible (`STATISTICAL_ANALYSIS_REPORT.md` §2). The same logic drives drift alerting: PSI (effect size) triggers alerts, p-values do not (TDL-014).
- *Weakness to be ready for:* "Your effect-size cut-offs (0.1 / 0.3 / 0.5) are arbitrary." They are conventions; they should be replaced by business-relevant thresholds where those exist.

## 2. Probability

**Q4. What is the Bayes-optimal AUC and how did you get it?**
- *Expected answer:* The AUC achieved by scoring with the true conditional probability P(y = 1 | x). No model using the same features can beat it **in expectation** (population AUC ≈ 0.670, estimated on 1M simulated rows). On a finite test set, the AUC of `p_true` is itself an estimate with a CI (0.659–0.676 here), and a fitted model can exceed it by chance (4.8% of bootstrap resamples; `results/metric_verification.json`).
- *In this project:* The simulator stores `p_true` (`churn_v2/data/sources.py::true_churn_probability`). Scoring the locked test set with `p_true` gives AUC 0.6674; the selected logistic regression gives 0.6668 (`docs/v2/results/simulated/final_results.json`, `bayes_reference`).
- *Weakness to be ready for:* "So your model is useless at 0.667?" No: the outcome is Bernoulli noise around probabilities between 0.05 and 0.95, so ≈ 0.67 is the population ceiling in expectation; 0.6674 is its finite-sample estimate on this test set. On real data you don't know the ceiling, which is exactly why the simulator was used.

**Q5. How is the simulated label generated?**
- *Expected answer (project-specific):* `p_true = clip(0.18 + 0.30·calls/10 + 0.20·delay/30 + 0.15·(1 − usage/30) + contract_bonus + 0.10·(1 − min(tenure,36)/36), 0.05, 0.95)`, then `churned ~ Bernoulli(p_true)`.
- *In this project:* `docs/v2/DATASET_CARD.md` §1.2; `sources.py::generate_simulated`; test `test_noise_features_do_not_enter_true_probability`.
- *Weakness to be ready for:* "Independent uniform features and an additive model make everything easy." Yes. It is a method-validation device, not evidence about real customers.

**Q6. What does a 95% bootstrap confidence interval for AUC mean here?**
- *Expected answer:* Resample the evaluation set with replacement (stratified by class), recompute AUC, and take the 2.5th and 97.5th percentiles. It captures sampling variability of the test set, not model-training variability.
- *In this project:* `churn_v2/evaluation/bootstrap.py::bootstrap_ci` (stratified percentile bootstrap). Simulated test AUC 0.6668, CI 0.6582–0.6754, 500 resamples.
- *Weakness to be ready for:* "It ignores variance from retraining." Correct; a repeated-split or nested-CV estimate would capture that.

## 3. EDA

**Q7. What was the most important EDA finding?**
- *Expected answer:* The one that changes how results must be interpreted.
- *In this project:* The Kaggle training file is labelled by deterministic rules. Monthly contract, support calls > 5, payment delay > 20, total spend < 500 and age > 50 each give 100% churn; the first four together cover 51.1% of rows, and the rest churn at 11.4% (`docs/v2/results/eda/kaggle__rule_purity.csv`, `statistics.py::rule_purity`). This led to the two-track design (TDL-003).
- *Weakness to be ready for:* "Why didn't the original team notice?" The legacy notebook concatenated train and test files and reported accuracy; nobody looked at purity per segment. V2 records this in `BASELINE_AUDIT.md`.

**Q8. How did you compare the Kaggle training and testing files without using the labels?**
- *Expected answer:* Per-feature distribution comparison: KS / Cramér's V and PSI.
- *In this project:* `statistics.py::partition_comparison`. PSI: support_calls 0.381, payment_delay_days 0.272, total_spend 0.161, contract_length 0.109, age 0.105 (`docs/v2/EDA_REPORT.md` §5). Train vs validation max PSI 0.0002 (`docs/v2/results/eda/summary.json`).
- *Weakness to be ready for:* "Customer IDs overlap — are they the same customers?" No: 62,995 IDs overlap numerically but Age agrees only 2% of the time, so IDs are not used across files (`DATASET_CARD.md`).

**Q9. Did you treat outliers?**
- *Expected answer:* Only if detected and justified.
- *In this project:* IQR (1.5×) and robust MAD z > 3.5 found 0 outliers; no capping (`DATA_QUALITY_REPORT.md`). Stress test `outliers_total_spend_x10_5pct` checks robustness: simulated AUC 0.6765 → 0.6753 (`docs/v2/results/simulated/stress_tests.csv`).
- *Weakness to be ready for:* "Real data is never this clean." Agreed — this is a limitation of synthetic data.

## 4. Feature Engineering

**Q10. Which features did you engineer, and did they help?**
- *Expected answer:* Describe features and an ablation with a decision rule set in advance.
- *In this project:* 7 ratios / interactions plus 2 fixed-edge bins in `churn_v2/features/engineering.py::FeatureEngineer` (row-wise, no fitted state). Kaggle LR CV AUC 0.9602 → 0.9738 (+0.0135); LightGBM unchanged; simulated +0.0002 / +0.0003 (`FEATURE_ENGINEERING_REPORT.md` §2). Rule TDL-011 needs > 1 CV-SD gain for both LR and LightGBM, so features were not adopted.
- *Weakness to be ready for:* "You threw away a +0.0135 gain." It is a gain on a rule-labelled file, for one model family. It is recorded as a model-specific recommendation for linear deployments.

**Q11. Why fixed-edge bins and not quantile bins?**
- *Expected answer:* Fixed edges need no fitted statistics, so there is no leakage risk and the transform is identical offline and online.
- *In this project:* `tenure_group`, `spend_group` (`DATA_DICTIONARY.md`); test `test_feature_engineer_is_rowwise`.
- *Weakness to be ready for:* "Quantile bins adapt to the data." Yes, but they must then be fitted inside each training fold.

## 5. Feature Selection

**Q12. How did you evaluate feature-selection methods?**
- *Expected answer:* Put each selector inside the CV pipeline so it is refitted per fold; compare CV AUC, number of features and stability across folds.
- *In this project:* `churn_v2/features/selection.py::make_selector` (variance, correlation, MI, RFECV, L1, tree) and `selection_stability` (mean pairwise Jaccard). L1 kept exactly the 5 true signal features with Jaccard 1.00 and CV AUC 0.6687, equal to using all features (`docs/v2/results/simulated/stage_features.csv`).
- *Weakness to be ready for:* "No selector improved AUC — so why bother?" Parsimony and interpretability; the final model kept all raw features (`FEATURE_SELECTION_REPORT.md` §4).

**Q13. Why is mutual information unreliable here?**
- *Expected answer:* The kNN MI estimator has positive small-sample bias for continuous features with small true MI.
- *In this project:* On simulated data, noise feature `age` got MI 0.0059 vs true signal `usage_frequency` 0.0040; MI selection had Jaccard 0.54 (`STATISTICAL_ANALYSIS_REPORT.md` §4, `stage_features.csv`).
- *Weakness to be ready for:* "Would MI work with more data?" Bias falls with n, but stability should still be measured.

**Q14. Why did L1 recover the true set so well, and where would it fail?**
- *Expected answer:* The true model is additive with independent noise, which suits L1. It fails with strongly correlated features (it picks one arbitrarily) and with non-linear signal.
- *In this project:* On Kaggle (threshold rules), L1 dropped age, gender and last_interaction_days, and LightGBM CV AUC fell to 0.9709 vs 0.99998 (`FEATURE_SELECTION_REPORT.md` §3).
- *Weakness to be ready for:* "How did you choose C = 0.05?" It was fixed, not tuned per fold — a limitation; stability selection or a CV path would be better.

## 6. Class Imbalance

**Q15. Was the data imbalanced? What did you do?**
- *Expected answer:* Measure prevalence first; don't resample by default.
- *In this project:* Natural prevalence 0.567 (Kaggle) and 0.562 (simulated) — not imbalanced. A controlled 12.7% variant was created to study imbalance (`CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md` §1).
- *Weakness to be ready for:* "The low-prevalence set is artificial." Yes, and it is labelled as such.

**Q16. Why didn't resampling help?** *(uncomfortable)*
- *Expected answer:* AUC depends only on ranking. Class weights and resampling mostly shift the intercept (the base rate), which does not change rankings but makes probabilities wrong. "Low recall at 0.5" is a threshold problem.
- *In this project:* At 12.7% prevalence, LR: AUC 0.7141 (none) vs 0.7140 (class_weight); Brier 0.1032 vs 0.2166; mean predicted 0.128 vs 0.449; best F1 0.352 in both cases at different thresholds (0.18 vs 0.59). SMOTENC lowered AUC to 0.7004 (`docs/v2/results/simulated/stage_imbalance.csv`). Code: `churn_v2/models/registry.py::make_sampler`, `class_weight_params`.
- *Weakness to be ready for:* "At 1% prevalence resampling can help." Possibly, if a model cannot learn the minority class at all; that case was not tested.

**Q17. How do you make sure resampling doesn't leak?**
- *Expected answer:* Resample only inside training folds, as a pipeline step; never resample validation / test.
- *In this project:* imblearn pipeline steps; test `test_selector_and_sampler_fit_on_training_fold_only`.
- *Weakness to be ready for:* "SMOTE on one-hot columns creates invalid rows." That's why SMOTENC (categorical-aware) was used.

## 7. Data Leakage

**Q18. Name the leakage bugs you found in V1.**
- *Expected answer:* Concrete examples and how they were fixed.
- *In this project:* `docs/v2/BASELINE_AUDIT.md`: B1 test split used for XGBoost early stopping; B2 test set was a subset of the training file; B3 DAG evaluated on training data; B4 champion chosen by training F1; B7 LabelEncoder fitted before splitting. V2 test: `test_early_stopping_uses_validation_not_test`.
- *Weakness to be ready for:* "Were these your bugs?" They were in the team's V1 code; the V2 fixes were AI-assisted under my direction.

**Q19. How does `TestSetGuard` work?**
- *Expected answer (project-specific):* The locked test split is only returned when `open()` is called with purpose `"final_evaluation"`; any other purpose (HPO, selection, threshold, calibration) raises. Each access is logged.
- *In this project:* `churn_v2/data/splits.py::TestSetGuard`; test `test_locked_test_guard_blocks_non_final_use`; logs `docs/v2/results/{simulated,kaggle}/test_access_log.jsonl` show one access each (15,001 and 66,126 rows).
- *Weakness to be ready for:* "A developer can just read the parquet file." True — it is a guard-rail plus an audit log, not a security boundary.

**Q20. Is preprocessing leakage-safe?**
- *Expected answer:* All learned statistics (imputer medians, scaler moments, one-hot vocabulary, selector scores) must be fitted on training rows only.
- *In this project:* `FeatureEngineer → [sampler] → ColumnTransformer → [selector] → estimator` (`EXPERIMENTAL_PROTOCOL.md` §3); test `test_scaler_statistics_come_from_training_rows_only`. Spark window features are computed but deliberately not used for modelling (`PYSPARK_DATA_PROCESSING_REPORT.md` §1).
- *Weakness to be ready for:* "What about temporal leakage?" There are no timestamps on Kaggle, so it cannot be tested there.

## 8. Experimental Design

**Q21. Describe your split protocol.**
- *Expected answer:* Separate data for fitting, selection, calibration and final reporting.
- *In this project:* Stratified 60/15/10/15 (train / validation / calibration / locked test), seed 20261210, content-hash manifests (`data/splits.py::stratified_split`, `build_manifest`; TDL-004). Test `test_manifest_roundtrip_detects_tampering`.
- *Weakness to be ready for:* "Why not nested CV?" A single locked test is simpler to audit; nested CV would give better variance estimates.

**Q22. Why two tracks?**
- *Expected answer (project-specific):* Kaggle in-distribution metrics are meaningless (rule labels); the Kaggle testing file is a genuine shift test; the simulator gives ground truth for calibration and feature-selection recovery.
- *In this project:* TDL-003; results never pooled.
- *Weakness to be ready for:* "Neither track is real data." Correct — claims are limited to methodology (`MODEL_LIMITATIONS.md` item 1).

**Q23. What were the pre-registered decision rules, and why pre-register?**
- *Expected answer:* Fix rules before seeing test results to avoid garden-of-forking-paths bias.
- *In this project:* `EXPERIMENTAL_PROTOCOL.md` §4: model selection by validation AUC with paired-bootstrap ties broken by log loss then fit time; calibration "none" unless log loss improves > 0.001; threshold by expected cost.
- *Weakness to be ready for:* "Pre-registered with whom?" Only in the repository; there is no external registry.

## 9. Cross-validation

**Q24. What CV scheme did you use and why?**
- *Expected answer:* Stratified K-fold on training data for model and feature comparisons; folds must not see validation / test.
- *In this project:* 5-fold stratified CV (`churn_v2/models/training.py::cross_validate_spec`) for baselines and selectors; 3-fold inside Optuna. Kaggle CV uses a 60k stratified subsample of the 264,499-row training split (TDL-016). Test `test_cv_oof_covers_all_training_rows`.
- *Weakness to be ready for:* "Why subsample?" Compute budget on a 6-core laptop; Kaggle is near ceiling in-distribution, so extra data would not change conclusions.

**Q25. CV vs a held-out validation set — why both?**
- *Expected answer:* CV estimates generalization with variance; the validation split is for decisions that need a fixed set (early stopping, calibration selection, threshold).
- *In this project:* Simulated LR CV AUC 0.6687 ± 0.0021; validation AUC 0.6765 (`docs/v2/results/MODEL_COMPARISON.csv`).
- *Weakness to be ready for:* "Validation AUC is higher than CV." Sampling variation of a 14,999-row split; the test value (0.6668) is closer to CV.

## 10. Hyperparameter Optimisation

**Q26. How did you tune hyperparameters?**
- *Expected answer:* Bayesian / TPE search with a fixed budget, maximising CV AUC on training data only.
- *In this project:* Optuna TPE, seeded (`models/training.py::optimise`, search spaces in `models/registry.py::search_space`). Budgets: simulated 25 trials / 420 s per model; Kaggle 10 trials / 240 s (TDL-016). Simulated XGBoost CV AUC 0.6591 → 0.6685 (+0.0094); LR gain ≈ 0 (`docs/v2/results/simulated/stage_hpo.csv`).
- *Weakness to be ready for:* "Wall-clock budgets aren't reproducible." Correct — trial counts are recorded; on another machine the best parameters may differ (`REPRODUCIBILITY_GUIDE.md` §4).

**Q27. Did HPO change the model ranking?**
- *Expected answer:* Report whether tuning matters, not just that you did it.
- *In this project:* After tuning, CatBoost (0.6767), XGBoost (0.6765), LR (0.6765) and LightGBM (0.6762) were statistically tied on validation (`simulated/stage_select_validation.csv`, `selection.json`).
- *Weakness to be ready for:* "So HPO was wasted?" It showed boosting can match LR only after tuning; that is a useful negative result.

## 11. Logistic Regression

**Q28. Why was logistic regression selected over boosting?**
- *Expected answer:* Follow the decision rule: among models statistically tied on AUC, prefer lower log loss, then lower fit time.
- *In this project:* `experiments.py::stage_select`; paired bootstrap: CatBoost − LR ΔAUC CI [−0.00095, 0.00135], not significant (`simulated/stage_select_paired_bootstrap.csv`). LR had the lowest validation log loss (0.63641) and fit time 0.15 s.
- *Weakness to be ready for:* "LR wins because the generator is linear." Exactly — on this generator that is the expected outcome.

**Q29. Interpret a coefficient.**
- *Expected answer:* exp(β) is the odds ratio for a one-unit (here one-SD) increase, holding others fixed.
- *In this project:* `simulated/explain_lr_coefficients.csv`: support_calls odds ratio 1.512 per SD; contract Monthly 1.580.
- *Weakness to be ready for:* "One-hot with all levels and an intercept is collinear." The regularisation (C ≈ 0.496 after HPO) makes it identifiable; reference-level coding would be cleaner for interpretation.

**Q30. Why was label encoding wrong in V1?**
- *Expected answer:* Arbitrary integer codes for nominal variables impose a fake order on a linear model.
- *In this project:* B7 in `BASELINE_AUDIT.md`; V2 uses one-hot with `handle_unknown="ignore"` (TDL-010); test `test_onehot_handles_unknown_categories_and_no_label_encoding`.
- *Weakness to be ready for:* "Unknown categories become all zeros — silently?" `ModelBundle.validate_input` reports a warning; the API returns 422 for unknown levels.

## 12. Tree-based models

**Q31. Why do trees reach AUC ≈ 1.0 on Kaggle while LR reaches 0.960?**
- *Expected answer:* Labels are hard thresholds; trees represent thresholds exactly, linear models cannot.
- *In this project:* `EDA_REPORT.md` §4; `MODEL_COMPARISON.csv`. Neither number is an achievement (TDL-003).
- *Weakness to be ready for:* "Then why report them at all?" They are reported as evidence of the labelling artefact, never as performance.

**Q32. Random forest vs a single decision tree?**
- *Expected answer:* Bagging plus feature subsampling reduces variance.
- *In this project:* Simulated validation AUC: decision tree 0.6653 vs RF 0.6746; RF model size ~42 MB vs 16 KB for the tree (`MODEL_COMPARISON.csv`, baseline columns).
- *Weakness to be ready for:* "RF was significantly worse than CatBoost (paired bootstrap)." Yes: ΔAUC 0.0021, CI [0.00057, 0.0036].

## 13. Gradient Boosting

**Q33. How did you prevent overfitting in boosting?**
- *Expected answer:* Early stopping on a validation set, shallow trees, learning-rate shrinkage, subsampling, regularisation.
- *In this project:* `models/training.py::fit_final` early-stops on validation (not test; B1 fix). Tuned simulated XGBoost: max_depth 2, learning_rate 0.022, 400 trees (`simulated/stage_hpo.csv`).
- *Weakness to be ready for:* "Early stopping on validation then selecting on validation reuses the set." True — mild optimism; the locked test corrects for it.

**Q34. XGBoost vs LightGBM vs CatBoost?**
- *Expected answer:* Level-wise vs leaf-wise growth; CatBoost's ordered boosting and native categoricals.
- *In this project:* All three in `models/registry.py::make_estimator`; tied on simulated validation AUC.
- *Weakness to be ready for:* "Did you use native categorical handling?" No; all models share one-hot preprocessing for comparability.

**Q35. Why was XGBoost the Kaggle bundle?**
- *Expected answer:* Same rule as Q28.
- *In this project:* RF led on AUC; RF, LightGBM, CatBoost and XGBoost were tied; XGBoost won the tie-break (`kaggle/selection.json`).
- *Weakness to be ready for:* "Does it matter?" Not much: all of them fail similarly on the external file.

## 14. Model Evaluation

**Q36. Which metrics did you report and why?**
- *Expected answer:* Ranking (AUC, PR-AUC, Gini, KS), probability quality (log loss, Brier, ECE, calibration slope/intercept), and threshold metrics at a chosen threshold.
- *In this project:* `churn_v2/evaluation/metrics.py::full_report`. Simulated test: AUC 0.6668, PR-AUC 0.7105, log loss 0.6414, Brier 0.2254, ECE 0.0093.
- *Weakness to be ready for:* "Why not accuracy?" It depends on the threshold and the base rate; it was explicitly excluded (TDL-005).

**Q37. What do decile / lift tables show?**
- *Expected answer:* Churn rate by score decile; cumulative gain shows how many churners are captured by targeting the top k%.
- *In this project:* `metrics.py::decile_table`. Simulated test: top decile churn rate 0.809, lift 1.44; bottom decile 0.303 (`simulated/final_deciles_test.csv`).
- *Weakness to be ready for:* "On the external file the top 7 deciles all have score 1.0." Yes — the scores are saturated, so ranking within them is arbitrary (`kaggle/final_deciles_external.csv`).

**Q38. How do you compare two models properly?**
- *Expected answer:* Paired comparison on the same rows (paired bootstrap or DeLong), not overlapping CIs.
- *In this project:* `evaluation/bootstrap.py::paired_bootstrap_diff`; test `test_bootstrap_ci_contains_estimate_and_paired_diff_sign`.
- *Weakness to be ready for:* "Why not DeLong?" Bootstrap works for any metric; DeLong is AUC-specific and faster.

## 15. AUC / Gini

**Q39. Define AUC and Gini.**
- *Expected answer:* AUC = probability that a random positive is scored above a random negative. Gini = 2·AUC − 1 (accuracy ratio).
- *In this project:* `metrics.py::gini`; test `test_gini_and_ks_definitions`. Simulated test Gini 0.3336; external Kaggle Gini 0.3164.
- *Weakness to be ready for:* "Is AUC sensitive to calibration?" No — that's why calibration is measured separately.

**Q40. When is AUC misleading?**
- *Expected answer:* Under heavy imbalance (use PR-AUC too), when only the top of the ranking matters, and when labels are artefacts.
- *In this project:* Kaggle in-distribution AUC ≈ 1.0 is the clearest example.
- *Weakness to be ready for:* "External AUC 0.658 — still decent?" Ranking survives partially, but probabilities are unusable (ECE 0.495).

## 16. KS (discrimination vs drift test)

**Q41. What are the two different "KS" quantities?**
- *Expected answer:* (1) KS discrimination statistic = max(TPR − FPR) between score distributions of positives and negatives — a model-quality metric common in credit scoring. (2) The two-sample KS test comparing a feature or score distribution between reference and current data — a drift test with a p-value.
- *In this project:* (1) `metrics.py::ks_discrimination`: simulated test KS 0.2449. (2) `monitoring/drift.py::ks_test`: external score KS statistic 0.402, p ≈ 0 (`kaggle/stability_summary.json`). `EXPERIMENTAL_PROTOCOL.md` §5 states they are different.
- *Weakness to be ready for:* "Why not alert on KS p-values?" With n ≈ 10⁵ everything is significant; PSI is used for alerting (TDL-014).

**Q42. Why are KS discrimination and Youden's J related?**
- *Expected answer:* max(TPR − FPR) over thresholds equals the maximum Youden J statistic.
- *In this project:* Simulated Youden threshold 0.55 with J = 0.2608 on validation (`simulated/threshold_choice.json`), equal to validation KS 0.2631 up to the threshold-grid resolution.
- *Weakness to be ready for:* "Then why didn't you use Youden?" It ignores costs; the cost threshold was used.

## 17. Calibration

**Q43. How did you measure calibration?**
- *Expected answer:* Reliability diagram, ECE, Brier, and logistic recalibration intercept / slope (ideal 0 / 1).
- *In this project:* `metrics.py::expected_calibration_error` (10 quantile bins), `calibration_intercept_slope`, `reliability_table`. Simulated test ECE 0.0093, slope 0.989, intercept −0.008, and — uniquely — MAE vs true probability 0.0132 (`simulated/final_results.json`).
- *Weakness to be ready for:* "ECE depends on binning." Yes; that's why slope/intercept and Brier are also reported.

**Q44. Platt vs isotonic, and why did you end up with no calibrator?**
- *Expected answer:* Platt = parametric sigmoid on the logit, data-efficient; isotonic = flexible, monotone, needs more data, can overfit.
- *In this project:* `churn_v2/evaluation/calibration.py::ProbabilityCalibrator`, fitted on the 10% calibration split. LR validation log loss: none 0.636409, sigmoid 0.636404, isotonic 0.637061 — improvement < 0.001, so "none" (`simulated/stage_calibration.csv`; TDL-012). LightGBM did benefit: ECE 0.0128 → 0.0085 with sigmoid.
- *Weakness to be ready for:* "Is 0.001 arbitrary?" Yes, it is a materiality threshold fixed in advance.

**Q45. Calibration under shift.**
- *Expected answer:* Calibration is the first thing to break under prevalence or covariate shift.
- *In this project:* External Kaggle: mean predicted 0.969 vs prevalence 0.474, ECE 0.4952, slope 0.381. Simulated stress `prevalence_shift_to_0.2`: AUC 0.676 but ECE 0.329 (`simulated/stress_tests.csv`). Simulated stream ECE 0.0132 → 0.0828 over 30 days.
- *Weakness to be ready for:* "So recalibrate on the new data?" Only with new labels. Recalibration fixes base-rate shift, not a changed labelling rule.

## 18. PSI

**Q46. Define PSI and its thresholds.**
- *Expected answer:* PSI = Σ (aᵢ − eᵢ)·ln(aᵢ/eᵢ) over bins fitted on the reference. Rule of thumb: < 0.10 stable, 0.10–0.25 moderate, > 0.25 major.
- *In this project:* `churn_v2/monitoring/psi.py::fit_bins` (10 reference-quantile bins, plus missing / other bins), `psi` (ε = 1e-4), `classify_psi`. Thresholds configurable; documented as heuristics.
- *Weakness to be ready for:* "Why ε?" Empty bins would give log(0); tests `test_psi_handles_missing_out_of_range_and_empty_bins`, `test_psi_with_scores_concentrated_near_one`.

**Q47. What did PSI detect?**
- *Expected answer:* Concrete results.
- *In this project:* External Kaggle: score PSI 1.2107, support_calls CSI 0.381 and payment_delay_days 0.272 (major), three moderate; status `alert`; recommendation "Retrain a challenger … Do not auto-promote" (`kaggle/stability_summary.json`). Simulated stream: first alert on 2026-02-06 (simulated day 6) when support_calls CSI jumped to 0.674 (`simulated/monitoring_stream_daily.csv`).
- *Weakness to be ready for:* "Why did a +3 drift trigger on day 6, not gradually?" support_calls is an integer, and the drift is rounded, so a one-unit shift appears at once and moves many rows between discrete bins.

**Q48. PSI vs CSI?**
- *Expected answer:* PSI on the score; CSI (characteristic stability index) is the same formula per input feature.
- *In this project:* `StabilityMonitor.report` emits both ("PSI (score)" and per-feature rows).
- *Weakness to be ready for:* "PSI alerted but AUC didn't drop on the stream." Correct — AUC stayed 0.658–0.702. PSI detects population change, not necessarily harm; that's why the response is "retrain a challenger and gate it", not "replace".

## 19. Explainable AI

**Q49. Which XAI methods and what did they show?**
- *Expected answer:* Global (SHAP mean |value|, permutation importance), local (SHAP waterfall), effect shape (PDP/ICE).
- *In this project:* `churn_v2/pipelines/post_model.py::stage_explain` (shap `LinearExplainer` for LR, `TreeExplainer` for XGBoost; sklearn `permutation_importance` and `partial_dependence`). Simulated: top-5 permutation features = the 5 true signal features; noise < 0.00012 AUC drop (`simulated/explain_permutation_importance.csv`). Figures `docs/v2/figures/shap_*.png`, `pdp_ice_*.png`.
- *Weakness to be ready for:* "SHAP and permutation disagree on Kaggle ranking for age vs total_spend." Different quantities: SHAP measures contribution to log-odds; permutation measures AUC loss.

**Q50. Are explanations causal?**
- *Expected answer:* No. They describe the model, not the world.
- *In this project:* On Kaggle the PDP for support_calls jumps from 0.982 at 5 calls to 0.9999 at 6 — the model reproduces the "> 5" labelling rule (`kaggle/explain_summary.json`). `MODEL_LIMITATIONS.md` item 6.
- *Weakness to be ready for:* "Can you recommend 'reduce support calls'?" No — intervention effects need experiments.

**Q51. PDP pitfalls?**
- *Expected answer:* Assumes feature independence; can show impossible combinations; ICE reveals heterogeneity.
- *In this project:* Features are independent by construction on the simulator, so PDP is valid there.
- *Weakness to be ready for:* "On real correlated data?" Use ALE plots instead.

## 20. Fairness

**Q52. What fairness diagnostics did you compute?**
- *Expected answer:* Group metrics with CIs, demographic parity difference, equal opportunity / equalized odds differences, minimum group size.
- *In this project:* `churn_v2/evaluation/segments.py::segment_table`, `fairness_summary`. Simulated test, gender: DPD 0.0003, EOD 0.0005; contract: EOD 0.0078, TPR-gap CIs do not overlap (`simulated/final_fairness_test.json`).
- *Weakness to be ready for:* "Is that compliant?" No compliance claim; diagnostics only (`MODEL_LIMITATIONS.md` item 5).

**Q53. Kaggle age has demographic parity difference 0.560 — is the model unfair?**
- *Expected answer:* Parity differences can reflect true base-rate differences; equal opportunity compares error rates.
- *In this project:* The labels say "age > 50 ⇒ churn", so predictions differ by age; EOD is 0.00017 (`kaggle/final_fairness_test.json`).
- *Weakness to be ready for:* "In credit, using age may be restricted." Correct; feature legality is a governance decision outside this project.

## 21. SQL

**Q54. Which SQL techniques did you use?**
- *Expected answer:* CTEs, window functions, conditional aggregation.
- *In this project:* `churn_v2/sql/queries.sql`: `ROW_NUMBER() OVER (PARTITION BY …)` duplicate detection, `NTILE(10)` deciles, `PERCENT_RANK`, `LAG` and 7-day rolling `AVG() OVER (ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)`; runner `analysis/sql_analytics.py::run` (`SQL_ANALYTICS_REPORT.md`).
- *Weakness to be ready for:* "Did you run it on Trino?" No — DuckDB 1.1.3; Trino was not running (TDL-008).

**Q55. How did you verify SQL feature logic?**
- *Expected answer:* Compare SQL output to the reference implementation row by row.
- *In this project:* `sql_analytics.py::parity_with_pandas`: max abs diff 0.0 on all 7 numeric features, 0 categorical mismatches, on 264,499 + 150,000 rows (`docs/v2/results/sql/sql_pandas_parity.json`); test `test_sql_feature_parity`. Integer division handled by multiplying by `1.0`.
- *Weakness to be ready for:* "Engine differences?" `LN`, `GREATEST`, `PERCENT_RANK` exist in both; integer-division semantics differ.

## 22. PySpark

**Q56. Describe your Spark pipeline.**
- *Expected answer:* Bronze (raw with explicit schema), Silver (clean, validate, quarantine, dedupe), Gold (features, aggregates).
- *In this project:* `churn_v2/spark/spark_pipeline.py`: explicit `StructType`, `PERMISSIVE`, quarantine dataframe, `dropDuplicates`, window features, `repartition(8, "contract_length")`. 440,832 valid rows, 0 quarantined; parity with pandas 8.9e-16 (`docs/v2/results/spark_pipeline_results.json`); test `test_spark_gold_matches_pandas`.
- *Weakness to be ready for:* "Spark took 27.95 s vs 1.00 s in pandas." Yes — JVM start-up and serialisation dominate at 0.5M rows. Local mode only; no cluster.

**Q57. Why are window features not used in the model?**
- *Expected answer:* A cohort statistic computed over all rows leaks across train/test.
- *In this project:* `PYSPARK_DATA_PROCESSING_REPORT.md` §1.
- *Weakness to be ready for:* "How would you use them safely?" Compute them from training data only (or point-in-time) and join.

## 23. Feature Store

**Q58. Did you use a feature store?**
- *Expected answer:* Honest status.
- *In this project:* A Feast repository exists from the V1 team (`data-pipeline/churn_feature_store/churn_features/feature_repo/`). It was not executed in V2 (Feast not installed; Redis needs Docker); the serving tests monkeypatch the online lookup. A static review (`docs/v2/FEATURE_STORE_VALIDATION_REPORT.md`) found the 10 model feature names match, but the binned features (`spend_group` / `tenure_group`) are defined differently in the Gold DAG and in churn_v2 — harmless today because no model uses them. Status IMPLEMENTED_NOT_EXECUTED.
- *Weakness to be ready for:* "Then how do you avoid training–serving skew?" The whole preprocessing is serialised in `ModelBundle`; test `test_bundle_serialization_roundtrip` and the API-vs-bundle consistency test.

**Q59. What problem does a feature store solve, and what is point-in-time correctness?**
- *Expected answer:* Shared feature definitions, offline/online consistency, and point-in-time joins so a training row only sees feature values available at prediction time.
- *In this project:* Not applicable to snapshot data; V1's `prepare_feast_data.py` used random timestamps, which V2 rejected as fabricated time (TDL-015).
- *Weakness to be ready for:* "Have you operated Feast?" No.

## 24. MLOps

**Q60. What is in a model bundle and why?**
- *Expected answer:* Everything needed to reproduce a prediction: preprocessing, model, calibrator, threshold, schema, lineage.
- *In this project:* `churn_v2/serving/bundle.py::ModelBundle` (`predict_frame` returns `probability_churn` plus separate `confidence`, fixing V1's `max(p, 1−p)`); lineage via `governance/lineage.py::lineage_record` (git commit, package versions, split manifest).
- *Weakness to be ready for:* "Pickle/joblib security?" Load only trusted artefacts; a signed registry would be needed.

**Q61. What latency did you measure, and how?**
- *Expected answer:* State the method precisely.
- *In this project:* `serving_pipeline/benchmark_serving.py`, **in-process FastAPI TestClient**, single process, no network, 500 requests: simulated LR bundle p50 / p95 / p99 = 23.4 / 30.8 / 36.4 ms; Kaggle XGBoost 26.4 / 31.1 / 34.7 ms. 1,000-record batch median 0.090 s / 0.116 s. A 1,001-record batch returns 400 because of the configured `MAX_BATCH_SIZE` (`docs/v2/results/serving_benchmark_*.json`).
- *Weakness to be ready for:* "Is that production latency?" No: no network, no multiple workers, no real traffic.

**Q62. What does your CI do?**
- *Expected answer:* Run tests on every push / PR; restrict publishing.
- *In this project:* `.github/workflows/ci.yml` runs churn_v2 and serving tests and model-pipeline tests; Docker push only on manual dispatch or `v*` tags (B20). Locally: churn_v2 41 unit + 4 integration, serving 29, model pipeline 30 tests pass.
- *Weakness to be ready for:* "Did CI pass on GitHub?" The workflows were reviewed and parsed but not run on GitHub.

## 25. Governance

**Q63. How does the promotion gate work?**
- *Expected answer:* Automated checks can only nominate; a named human approves; rollback exists; everything is audited.
- *In this project:* `churn_v2/governance/promotion.py::GatePolicy`, `evaluate_gate`, `LocalModelRegistry.register/approve/promote/rollback`, `AuditTrail`. Default policy: AUC ≥ 0.70 (simulated 0.60 because the ceiling is ≈ 0.67), ECE ≤ 0.05, data validation passed, score PSI ≤ 0.25. Tests `test_gate_blocks_on_any_failed_check`, `test_registry_requires_approval_and_supports_rollback`. MLflow exercised with a local file store (`*/governance_run.json`).
- *Weakness to be ready for:* see Q-U3 below.

**Q64. Why not use the locked test set as the gate?**
- *Expected answer:* Re-using it for every challenger turns it into a tuning set.
- *In this project:* `MODEL_APPROVAL_POLICY.md` §5.
- *Weakness to be ready for:* "Then what protects you from validation overfitting?" A fresh holdout per release, or a shadow / champion-challenger period with new labels.

**Q65. What governance documents exist?**
- *Expected answer:* Decision log, risk register, limitations, approval policy.
- *In this project:* `TECHNICAL_DECISION_LOG.md` (16 decisions), `MODEL_RISK_REGISTER.md` (13 risks), `MODEL_LIMITATIONS.md`, `MODEL_APPROVAL_POLICY.md`.
- *Weakness to be ready for:* "Writing a register isn't operating MRM." Agreed; there is no independent validator.

## 26. Monitoring

**Q66. What can and can't you monitor without labels?**
- *Expected answer:* Without labels: data drift (CSI), prediction drift (score PSI), data quality. With delayed labels: AUC, calibration. Concept drift needs labels.
- *In this project:* `monitoring/drift.py::drift_report` explicitly makes no concept-drift claim (test `test_drift_report_status_and_no_concept_drift_claim`); `MODEL_LIMITATIONS.md` item 7.
- *Weakness to be ready for:* "How would you get labels for churn?" After the outcome window ends — which also delays performance alerts.

**Q67. What did the simulation-based backtest show?**
- *Expected answer:* Compare retraining strategies over time.
- *In this project:* `post_model.py::stage_temporal`; mean over the last 5 simulated days: AUC 0.6894 (frozen) / 0.6892 (rolling 7-day) / 0.6894 (expanding), but ECE 0.0632 / 0.0242 / 0.0347 (`simulated/temporal_validation.json`). Retraining mainly fixes calibration, not ranking.
- *Weakness to be ready for:* "Is that out-of-time validation?" Only simulation-based; Kaggle has no timestamps (`kaggle/temporal_validation.json`: `NOT_APPLICABLE`).

**Q68. What stress tests did you run?**
- *Expected answer:* Missing values, shifts, outliers, unseen categories, population and prevalence shifts.
- *In this project:* `churn_v2/monitoring/stress.py::scenarios`, `prevalence_resample`; `*/stress_tests.csv`. In strict mode, missing values are rejected (`InferenceInputError`), e.g. "rejected: age: missing values". Simulated `corruption_shuffled_usage`: AUC 0.6765 → 0.6591.
- *Weakness to be ready for:* "These are not macro-economic stress tests." Correct — they are model-input stress tests.

## 27. Credit-risk transferable knowledge

**Q69. Which parts of this project transfer to credit-risk modelling?**
- *Expected answer:* Discrimination metrics (Gini, KS), calibration of probabilities (→ PD calibration), PSI/CSI monitoring (originated in credit scoring), leakage-safe and out-of-time protocols, LR with odds ratios (→ scorecards), governance / approval (→ model risk management).
- *In this project:* Sections 15–18 and 25. Status in `MISA_JD_FINAL_GAP_ANALYSIS.md`.
- *Weakness to be ready for:* "Have you built a scorecard?" No — WoE/IV, scorecards, PD and reject inference are NOT_IMPLEMENTED; a separate extension is proposed (gap analysis §5).

**Q70. How would you build a WoE/IV scorecard?**
- *Expected answer:* Fine-class then coarse-class bins (monotonic WoE), WoE = ln(%good / %bad) per bin, IV = Σ(%good − %bad)·WoE (rules of thumb: < 0.02 useless, 0.1–0.3 medium, > 0.5 suspicious), LR on WoE features, scale to points with PDO.
- *In this project:* Not implemented. Closest pieces: fixed-edge binning (`FeatureEngineer`), LR odds ratios (`explain_lr_coefficients.csv`), PSI bins.
- *Weakness to be ready for:* "Why might IV > 0.5 be suspicious?" Possible target leakage — exactly like the rule-based Kaggle features.

**Q71. What is reject inference and could you apply it here?**
- *Expected answer:* Credit models are trained only on accepted applicants; reject inference (augmentation, parcelling, fuzzy augmentation) tries to correct the selection bias. It cannot be validated without outcomes for rejects.
- *In this project:* NOT_APPLICABLE — churn data has no accept/reject decision.
- *Weakness to be ready for:* "So you have no experience with selection bias?" The closest analogue is the external shift test, which shows how a model trained on one population fails on another.

**Q72. How does out-of-time validation work in credit, and what did you do?**
- *Expected answer:* Train on earlier vintages, test on later vintages with complete performance windows; compare in-time vs OOT Gini and PSI.
- *In this project:* Only simulation-based (`simulated/temporal_backtest.csv`); no real dated data. This is the main gap the extension project addresses.
- *Weakness to be ready for:* "Then your OOT claim is weak." Yes — the status is PARTIALLY_VERIFIED at best.

---

## 28. Uncomfortable questions (prepare these first)

**Q-U1. Your Kaggle model has AUC 1.0. Why is that meaningless?**
- *Expected answer:* The training file is labelled by deterministic rules: Monthly contract, support calls > 5, payment delay > 20, spend < 500 and age > 50 each give 100% churn; four rules cover 51.1% of rows (`eda/kaggle__rule_purity.csv`). A tree just rediscovers the rules. On the testing file, which follows different rules (prevalence 0.474 vs 0.567, support_calls PSI 0.381), AUC is 0.6582 and ECE 0.4952 (`kaggle/final_results.json`).
- *In this project:* TDL-003; `DATASET_CARD.md`; `MODEL_LIMITATIONS.md` item 1.
- *Weakness to be ready for:* "Then why use Kaggle at all?" As a realistic example of a distribution-shift failure and of how monitoring should detect it.

**Q-U2. Your cost-based threshold flags 99% of customers. Isn't that useless?**
- *Expected answer:* Under the assumed cost ratio FN = 5 × FP, the Bayes-optimal threshold for calibrated probabilities is 1/(1+5) ≈ 0.17. With a 56% base rate and a simulator minimum churn probability of 0.05, almost every customer has an expected loss above that, so "contact everyone" is optimal *under that assumption*. Validation optimum 0.21, 99.4% flagged, expected cost 0.435 vs 0.902 at 0.5 (`CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md` §5; `simulated/threshold_choice.json`). On test, 99.5% are flagged (`positive_rate` 0.9947).
- *In this project:* `evaluation/threshold.py::select_threshold`, `CostModel`, `expected_cost`; test `test_threshold_selection_objectives`.
- *Weakness to be ready for:* "So what would you deploy?" The threshold is a business parameter: with a real contact budget, use top-k targeting by score (decile table: top decile churn rate 0.809) or real costs. The 5:1 ratio is illustrative.

**Q-U3. Your governance gate passed models that failed on external data. So the gate doesn't work?**
- *Expected answer:* The gate did what it was designed to do: it checks validation-split metrics (in-distribution), where all 6 Kaggle candidates had AUC ≥ 0.96 and score PSI ≤ 0.00025, so all reached `pending_human_approval` (`kaggle/governance_run.json`). It cannot see a shift it isn't shown. The external file was deliberately kept out of all decisions so it remained an unbiased test. The *monitoring* layer caught the failure (score PSI 1.21, `alert`).
- *Fix:* add an out-of-distribution / scenario check to the gate (stress scenarios, calibration slope, segment checks), require a human reviewer to read the stability report (already in the policy), and use a shadow period with production-reference PSI before promotion.
- *Weakness to be ready for:* "Then what is a gate worth?" It prevents known failure modes (V1 promoted by training F1 with a non-blocking threshold, B4–B6). It is not a guarantee against unknown shift.

**Q-U4. Resampling didn't help. Did you do it wrong?**
- *Expected answer:* No — see Q16. Ranking metrics were unchanged or worse; probabilities were distorted (Brier 0.1032 → 0.2166); the same best F1 (0.352) is reached by lowering the threshold on the unweighted model. Leakage was prevented by resampling only inside training folds.
- *Weakness to be ready for:* "SMOTE is standard practice." It is common, not necessarily correct; the evidence here says to calibrate and choose thresholds instead.

**Q-U5. What exactly was AI-assisted, and what did you do yourself?**
- *Expected answer (honest):* V1 is a team project: the upstream author built the skeleton, a team member added boosting models, Kafka/Airflow/Trino and CI, and I made 2 small commits. **All V2 code, tests, experiments and documents** were produced with an AI coding assistant (Claude) working under my instructions and review; commits carry a `Co-Authored-By: Claude` trailer (`CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md`). My role was direction, review, decisions and verification. I have reproduced and can explain: *[fill in only the items ticked in the checklist in `CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md` §3]*.
- *Weakness to be ready for:* "Then how do I know you understand it?" Offer to walk through any module and re-derive any number live — and only make that offer after completing the checklist.

**Q-U6. The simulated AUC is 0.667. Isn't that a weak model?**
- *Expected answer:* It is statistically indistinguishable from the finite-sample Bayes reference on the same rows (paired difference −0.0007, 95% CI [−0.0015, +0.0002]). The meaningful result is "at the reference, and calibrated to the truth (MAE 0.0132)". The measured ECE of 0.009 sits close to the ECE noise floor of the perfectly calibrated `p_true` (0.0072).
- *Weakness to be ready for:* "What would you get on real data?" Unknown; no real data was used.

**Q-U7. Docker, Kafka, Airflow and Trino are on your stack list. Did you run them?**
- *Expected answer:* No. The Docker daemon was unavailable. Configuration was updated and reviewed; the Airflow DAG was tested with Airflow stubbed; MLflow ran with a local file store; SQL ran on DuckDB (`MODEL_LIMITATIONS.md` item 8; `SERVING_VALIDATION_AND_SECURITY_REPORT.md` §4).
- *Weakness to be ready for:* "Then don't list them." Agreed — the CV stack lines in `CV_*.md` list only what was executed.

**Q-U8. "5,000 events/day" and "1,000 records per request" — production numbers?**
- *Expected answer:* No. 5,000/day is the configured volume of a simulated 30-day stream (150,000 rows); 1,000 is the configured `MAX_BATCH_SIZE`. Measured latency is in-process TestClient.
- *Weakness to be ready for:* "What throughput can it handle?" Not measured with network or multiple workers; the in-process batch rate (≈ 11,057 records/s for the LR bundle) is an upper-bound-style indicator, not a capacity figure.

## Addendum — release hardening

**Q81. All six Kaggle candidates passed your gate, yet the chosen model failed externally. What did you change?**
- *Expected answer:* I separated *selection eligibility* (which candidate is best on validation: Gates B and C) from *deployment eligibility*, which is scope-specific and requires Gates A–F: data quality, discrimination, calibration, stability/robustness against a sample of the target population, deployment reliability and named human approval. A scope without a target sample is NOT_VERIFIED, and a scope with evidence of shift is BLOCKED.
- *In this project:* `churn_v2/src/churn_v2/governance/policy.py`, `deployment_review.py`. Kaggle external scope: BLOCKED by Gate D (score PSI 1.21, AUC 0.658, ECE 0.495). In-distribution scopes: PENDING_HUMAN_APPROVAL. The demo champions were revoked because their "approval" was a placeholder (`docs/v2/results/*/deployment_review.json`, `tests/unit/test_deployment_policy.py`).
- *Weakness to be ready for:* "Didn't you just use the external data to design the gate?" The external result motivated the *policy structure*; the thresholds are generic policy constants. No model, feature, calibration or threshold was re-tuned on external or test data, and external eligibility stays BLOCKED until new independent data exists.

**Q82. Is ECE = 0.009 good?**
- *Expected answer:* It must be compared with the estimator's noise floor. On the same 15,001 rows, the perfectly calibrated `p_true` has ECE 0.0072 (quantile-10 bins). ECE also moves between 0.0055 and 0.0134 with the binning scheme. So the model's miscalibration is small and mostly estimator noise; the exact value should not be over-interpreted (`results/metric_verification.json`).
