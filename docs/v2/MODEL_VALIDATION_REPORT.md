# Model Validation Report

**Validator:** this report was produced by the development process (AI-assisted). It is an **internal validation, not an independent or external validation**. Its findings were then reviewed in `FINAL_INDEPENDENT_AUDIT.md`, using a separate review context.

## 1. Conceptual soundness

| Area | Assessment |
|---|---|
| Problem formulation | Binary churn classification on cross-sectional snapshots. No prediction time or outcome window exists, so the task is **not** future churn prediction. Stated in the model card |
| Data | Kaggle data is rule-labelled and synthetic; simulated data has known truth. A two-track design avoids over-claiming (TDL-003) |
| Method | Fold-safe preprocessing, CV/HPO on train only, selection / calibration / threshold on validation, single locked-test evaluation, external shift test |
| Model choice | Selected by pre-registered rules (validation AUC + paired bootstrap + log-loss tie-break). The simulated choice (LR) agrees with the known additive data-generating process |

## 2. Outcome analysis (locked test, one-time)

| Gate criterion (validation) | Simulated policy | Simulated LR | Kaggle policy | Kaggle XGBoost |
|---|---|---|---|---|
| ROC-AUC ≥ min | 0.60 | 0.677 ✔ | 0.70 | 1.000 ✔ |
| ECE ≤ 0.05 | ✔ | 0.010 ✔ | ✔ | 0.0002 ✔ |
| Score PSI (validation vs train) ≤ 0.25 | ✔ | ✔ | ✔ | ✔ |
| Data validation | ✔ | ✔ | ✔ | ✔ |
| **Gate result** | | pending_human_approval | | pending_human_approval |

- **Locked test:** simulated AUC 0.667 (equal to the Bayes optimum, 0.667), ECE 0.009; Kaggle AUC 1.000.
- **Benchmarking:** the selected models beat `DummyClassifier` (AUC 0.5) by a wide margin and tie the best tuned ensembles.

## 3. Ongoing monitoring and limitations — key validation finding

**The validation gate passed all six Kaggle candidates, yet the selected model failed on the external shifted file:** AUC 0.658, ECE 0.495, accuracy 0.503. Gate metrics computed on in-distribution validation data cannot detect a change in the data-generating process. The controls that *did* detect it are:
- score PSI (1.21) and feature CSI on new data, without labels;
- performance monitoring once labels are available.

**Validator conclusion:**
- The Kaggle-track model is **not fit for use on populations resembling the external file** without retraining.
- The simulated-track model is fit for its intended demonstration purpose.
- Neither model is fit for real-world decisions.

## 4. Sensitivity and stress testing

See `STRESS_TEST_REPORT.md`:
- loud failure on missing inputs (strict mode);
- calibration is sensitive to covariate and prevalence shift, while ranking is robust;
- the threshold is sensitive to the cost assumption (`CLASS_IMBALANCE_AND_THRESHOLD_REPORT.md`).

## 5. Reproducibility check

- Splits are regenerated from manifests with identical content hashes (`load_split(verify=True)`).
- Bundles carry the git commit, package versions and split manifest. MLflow runs carry the same tags (`governance_run.json`).

## 6. Open issues

See `KNOWN_LIMITATIONS.md` and `MODEL_RISK_REGISTER.md`. The main ones are: no real data, the infrastructure was not executed, and HPO is wall-clock bounded.
