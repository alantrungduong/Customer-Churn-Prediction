# CV — Version A: Data Scientist (MISA)

Emphasis: EDA and statistics, feature selection, leakage-safe protocol, calibration, threshold/cost, XAI, PSI monitoring. Every number is traceable to `VERIFIED_CV_CLAIMS.md` (claim IDs in brackets are for the owner; remove them on the CV).

---

**Customer Churn Prediction — leakage-safe modelling, calibration and monitoring (team / portfolio project)** | Python, pandas, scikit-learn, XGBoost / LightGBM / CatBoost, Optuna, SHAP, SQL (DuckDB), PySpark, MLflow
*Team project; V2 data-science layer built through AI-assisted development under my direction.*

- Directed EDA and hypothesis testing (Mann–Whitney U, χ² / Cramér's V, Holm and Benjamini–Hochberg correction). This showed that a public churn dataset is labelled by deterministic rules (on the 264,499-row training split, 4 rules cover 51.1% of rows at 100% churn). On a simulator with known ground truth, the tests made 10/10 correct signal/noise decisions. [C2, C7]
- Led a benchmark of 6 feature-selection methods inside 5-fold CV with Jaccard stability. L1 logistic regression recovered exactly the 5 true signal features (stability 1.00) at unchanged CV ROC-AUC (0.6687). Mutual-information selection was unstable (Jaccard 0.54). [C6]
- Defined a leakage-safe protocol: stratified 60/15/10/15 splits with hash manifests, fold-safe pipelines and a test set opened once for evaluation. Compared 7 models with Optuna and paired bootstrap. The selected logistic regression reached test ROC-AUC 0.6668 (95% CI 0.6582–0.6754) against a Bayes-optimal 0.6674, with Gini 0.334 and KS 0.245. [C1, C15]
- Led calibration validation against the true probabilities (ECE 0.009, mean absolute error 0.013). Showed that class weighting at 12.7% prevalence doubled the Brier score (0.103 → 0.217) without improving AUC. Replaced the 0.5 cut-off with an expected-cost threshold (FN = 5 × FP) selected on validation. [C8, C9, C10]
- Directed model explanation with SHAP, permutation importance, PDP and odds ratios. The top-5 permutation features matched the 5 true drivers, and on the rule-labelled data the PDP reproduced the generating rule (support calls > 5). [C11]
- Directed PSI/CSI drift monitoring, which flagged an external distribution shift (score PSI 1.21; 2 major and 3 moderate feature shifts) on which ROC-AUC fell to 0.658 and ECE rose to 0.495. It also raised its first alert on day 6 of a 30-day simulated drift stream. [C3, C4, C5]

---

### Owner note (not for the CV)

- **Attribution:** team / portfolio project. The V1 code is team work (upstream author plus team members). All V2 work was implemented with an AI coding assistant under my direction. Verbs like "Designed / Ran / Implemented" are allowed only after completing the reproduce-and-explain checklist in `CONTRIBUTION_AND_AI_ASSISTANCE_LOG.md` §3. Until then, use "Contributed to / Directed the implementation of".
- **Interview traps:** the cost threshold flags 99.4% of customers; the gate passed Kaggle models that fail on external data; simulated AUC 0.667 looks low but is the ceiling. Prepare these with `TECHNICAL_INTERVIEW_GUIDE.md`.
- **Never** label this as credit scoring, and never quote the in-distribution Kaggle AUC ≈ 1.0.
