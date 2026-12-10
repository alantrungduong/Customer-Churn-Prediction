# CV — Version B: Data Scientist (general)

Balanced emphasis: problem diagnosis, experimental design, modelling, robustness and data engineering. Every number is traceable to `VERIFIED_CV_CLAIMS.md` (claim IDs in brackets are for the owner; remove them on the CV).

---

**Customer Churn Prediction — end-to-end, leakage-safe ML workflow (team / portfolio project)** | Python, pandas, scikit-learn, XGBoost / LightGBM / CatBoost, Optuna, SHAP, SQL (DuckDB), PySpark, MLflow, FastAPI
*Team project; V2 data-science layer built through AI-assisted development under my direction.*

- Identified during EDA that a public churn dataset is labelled by deterministic rules, which made its in-distribution AUC of about 1.0 meaningless. Defined a two-track evaluation instead: an external shifted test file plus a simulator with known true probabilities. [C2, C3]
- Defined a leakage-safe protocol (stratified 60/15/10/15 splits, hash manifests, fold-safe pipelines, test set opened once) and compared 7 models with Optuna and paired bootstrap. The selected model reached test ROC-AUC 0.6668 against the finite-sample Bayes reference 0.6674, with a mean absolute error of 0.013 against the true probabilities. [C1, C10, C15]
- Led a comparison of feature engineering and 6 feature-selection methods inside cross-validation. L1 logistic regression recovered exactly the 5 true signal features (Jaccard stability 1.00) at unchanged CV AUC (0.6687). Engineered features were rejected by a pre-registered adoption rule. [C6]
- Analysed and showed that resampling and class weighting did not improve ranking and doubled the Brier score at 12.7% prevalence (0.103 → 0.217). Re-framed "low recall" as a threshold problem and selected an expected-cost threshold on validation. [C8, C9]
- Directed robustness stress tests. On an externally shifted file, ROC-AUC fell to 0.658 and ECE rose to 0.495, and PSI monitoring flagged the shift (score PSI 1.21). A simulated prevalence shift to 20% left AUC at 0.676 but raised ECE to 0.329. [C3, C4]
- Directed re-implementation of the feature pipeline in SQL (DuckDB, window functions) and PySpark (local mode). Outputs matched pandas (SQL max abs diff 0.0 on 264,499 rows; Spark 8.9e-16 on 440,832 rows). Explained models with SHAP and permutation importance. [C11, C13]

---

### Owner note (not for the CV)

- **Attribution:** team / portfolio project. The V1 code is team work. All V2 work was implemented with an AI coding assistant under my direction. Use "Designed / Built / Showed" only after completing the checklist in `CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md` §3; otherwise use "Directed / Contributed to".
- The prevalence-shift figures are from `docs/v2/results/simulated/stress_tests.csv` (scenario `prevalence_shift_to_0.2`: ROC-AUC 0.6761, ECE 0.3291).
- SQL ran on DuckDB, not Trino. Spark ran in local mode and was slower than pandas (27.95 s vs 1.00 s). Do not imply big-data scale.
