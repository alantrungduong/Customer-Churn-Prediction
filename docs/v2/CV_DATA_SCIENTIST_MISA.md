# CV — Version A: Data Scientist (MISA)

Bullets follow the priority order requested for MISA. Every number is traceable to `VERIFIED_CV_CLAIMS.md` (the claim IDs in brackets are for the owner; remove them on the CV). Synthetic and controlled-experiment results are labelled as such inside the bullet.

---

**Customer Churn Prediction — leakage-safe modelling, calibration and model-risk controls (team project)** | Python, pandas, scikit-learn, XGBoost / LightGBM / CatBoost, Optuna, SHAP, SQL, PySpark, MLflow
*Team project; V2 data-science layer built through AI-assisted development under my direction.*

- **Statistics & EDA:** Directed EDA and hypothesis testing (Mann–Whitney U, χ² / Cramér's V, Holm / Benjamini–Hochberg). This revealed that a public Kaggle churn dataset is labelled by deterministic rules, so its in-distribution AUC ≈ 1.0 was an artefact. On a simulator with known ground truth, the tests made 10/10 correct signal-vs-noise decisions. [C2, C7]
- **Experimental design & feature selection:** Defined a leakage-safe protocol (stratified 60/15/10/15 splits with hash manifests, fold-safe pipelines, a test set opened once for evaluation). Benchmarked 6 feature-selection methods inside CV; on synthetic data, L1 logistic regression recovered all 5 true signal features with fold stability (Jaccard) 1.00. [C1, C6]
- **Classical ML, CV & HPO:** Compared logistic regression, decision tree, random forest, XGBoost, LightGBM and CatBoost against a Dummy baseline, using 5-fold CV, Optuna and paired-bootstrap selection. On the synthetic locked test, the selected logistic regression reached ROC-AUC 0.667 (95% CI 0.658–0.675), statistically indistinguishable from the AUC of the true probabilities on the same rows (0.667). [C1, C15]
- **Calibration & risk-oriented evaluation:** Evaluated discrimination (AUC, Gini, KS) separately from calibration (Brier, ECE, slope / intercept). Predicted probabilities deviated from the true probabilities by 0.013 on average (synthetic). In a controlled 12.7%-prevalence experiment, class weighting doubled the Brier score without improving AUC, so expected-cost thresholds were used instead of resampling. [C8, C9, C10]
- **Stability, XAI, fairness & stress testing:** Directed PSI/CSI monitoring that flagged an external distribution shift on public data (score PSI 1.21), where AUC fell to 0.658 and ECE rose to 0.495. This case motivated a scope-specific deployment-eligibility policy (Gates A–F) that blocks a model that passed in-distribution validation. Also ran SHAP / permutation / PDP explanations, group fairness metrics with CIs, and 14 stress scenarios. [C3, C4, C11, C16]
- **SQL, PySpark & MLOps:** Directed SQL (DuckDB; CTEs and window functions) and PySpark (local mode) re-implementations of the feature pipeline, both verified against pandas (max abs diff 0.0 and 8.9e-16). Experiments were logged to MLflow with dataset hashes and the git commit, and models were served through a FastAPI service with explicit P(churn), confidence and threshold outputs. [C12, C13, C14]

---

### Owner note (not for the CV)

- **Attribution:** team project. The V1 code is team work (upstream author plus team members). All V2 work was implemented with an AI coding assistant under my direction. "Directed / Defined / Led" describes directing that work. Do **not** upgrade the verbs to "Built / Implemented" on the basis of reproducing a module: being able to reproduce and explain a module does not prove direct authorship (`CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md`).
- **Context:** all "synthetic" numbers come from a simulator with a known data-generating process. The "public data" numbers come from a Kaggle dataset found to be rule-labelled. Nothing comes from real customers or production.
- **Interview traps:** the cost threshold flags 99.4% of customers (synthetic, FN = 5 × FP); the original gate passed Kaggle models that fail on external data; the Bayes AUC is a finite-sample reference, not an absolute bound. Prepare these with `TECHNICAL_INTERVIEW_GUIDE.md`.
- **Never** label this as credit scoring.
