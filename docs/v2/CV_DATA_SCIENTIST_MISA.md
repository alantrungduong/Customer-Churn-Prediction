# CV — Version A: Data Scientist (MISA)

Bullets follow the priority order requested for MISA. Every number is traceable to `VERIFIED_CV_CLAIMS.md` (the claim IDs in brackets are for the owner; remove them on the CV). Synthetic and controlled-experiment results are labelled as such inside the bullet.

---

**Customer Churn Prediction — leakage-safe modelling, calibration and model-risk controls (team project)** | Python, pandas, scikit-learn, XGBoost / LightGBM / CatBoost, Optuna, SHAP, SQL, PySpark, MLflow
*Team project; V2 data-science layer built through AI-assisted development under my direction.*

- **EDA, statistics & feature engineering:** Directed EDA and hypothesis testing (Mann–Whitney U, χ² / Cramér's V, Holm / Benjamini–Hochberg) and a feature-engineering ablation. This revealed that a public Kaggle churn dataset is labelled by deterministic rules (its in-distribution AUC ≈ 1.0 is an artefact). On a simulator with known ground truth, the tests made 10/10 correct signal-vs-noise decisions. [C2, C7]
- **Feature selection, class imbalance & leakage prevention:** Defined a leakage-safe protocol (stratified 60/15/10/15 splits with hash manifests, fold-safe pipelines, a test set opened once for evaluation). On synthetic data, L1 selection recovered all 5 true signal features (fold Jaccard 1.00). In a controlled 12.7%-prevalence experiment, class weighting doubled the Brier score without improving AUC, so expected-cost thresholds were used instead. [C1, C6, C9, C10, C15]
- **Classical ML, cross-validation & HPO:** Compared logistic regression, decision tree, random forest, XGBoost, LightGBM and CatBoost against a Dummy baseline, using 5-fold CV, Optuna and paired-bootstrap model selection. The selected logistic regression reached a synthetic locked-test ROC-AUC of 0.667 (95% CI 0.658–0.675), statistically indistinguishable from the AUC of the true probabilities on the same rows. [C1, C15]
- **AUC/Gini/KS, calibration & experimental validation:** Evaluated discrimination (Gini 0.334, KS 0.245) separately from calibration (Brier, ECE, slope / intercept), with bootstrap CIs. Predicted probabilities deviated from the true probabilities by 0.013 on average (synthetic), and the measured ECE (0.009) was reported against its estimator noise floor (0.007). [C1, C8]
- **PSI, SHAP, fairness, stress testing & governance:** Directed PSI/CSI monitoring that flagged an external distribution shift on public data (score PSI 1.21), where AUC fell to 0.658 and ECE rose to 0.495. This led to a scope-specific deployment-eligibility policy (Gates A–F) that blocks a model that had passed in-distribution validation. Also ran SHAP / permutation / PDP explanations, group fairness metrics with CIs, and 14 stress scenarios. [C3, C4, C11, C16]
- **SQL, PySpark, Feature Store, MLflow & MLOps:** Directed SQL (DuckDB; CTEs and window functions) and PySpark (local mode) re-implementations of the feature pipeline, both matching pandas (max abs diff 0.0 / 8.9e-16). Validated Feast feature retrieval locally (SQLite online store; online/offline parity and point-in-time retrieval), logged experiments to MLflow with dataset hashes, and reduced the serving stack's code-scanning alerts from 898 to 45 through dependency remediation on a pending security branch (PR #17). [C12, C13, C14, C17]
---

### Owner note (not for the CV)

- **Attribution:** team project. The V1 code is team work (upstream author plus team members). All V2 work was implemented with an AI coding assistant under my direction. "Directed / Defined / Led" describes directing that work. Do **not** upgrade the verbs to "Built / Implemented" on the basis of reproducing a module: being able to reproduce and explain a module does not prove direct authorship (`CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md`).
- **Context:** all "synthetic" numbers come from a simulator with a known data-generating process. The "public data" numbers come from a Kaggle dataset found to be rule-labelled. Nothing comes from real customers or production.
- **Interview traps:** the cost threshold flags 99.4% of customers (synthetic, FN = 5 × FP); the original gate passed Kaggle models that fail on external data; the Bayes AUC is a finite-sample reference, not an absolute bound. Prepare these with `TECHNICAL_INTERVIEW_GUIDE.md`.
- **Never** label this as credit scoring.
