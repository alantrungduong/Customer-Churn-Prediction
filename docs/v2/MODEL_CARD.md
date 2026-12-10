# Model Card — Customer Churn Classifier V2

Two models are documented, one per evaluation track. Neither is trained on real customer data.

| | Simulated-track model | Kaggle-track model |
|---|---|---|
| Algorithm | Logistic Regression (L2, C = 0.50), standard-scaled numerics + one-hot categoricals | XGBoost 2.1.4 (Optuna-tuned, early-stopped on validation), one-hot categoricals |
| Calibration | none (validated: calibration gave no improvement) | none |
| Operating threshold | 0.21 (expected-cost minimiser, FN = 5 × FP, chosen on validation) | 0.47 (same rule) |
| Artifact | `churn_v2/artifacts/simulated/final_bundle.joblib` (+ `.json`) | `churn_v2/artifacts/kaggle/final_bundle.joblib` |
| Output | `probability_churn`, `predicted_class`, `confidence`, `threshold` | same |

## Intended use
- Ranking customers by churn risk for a retention-campaign **demonstration**.
- A teaching and portfolio example of leakage-safe modelling, calibration, monitoring and governance.
- **Intended users:** data scientists and reviewers evaluating the methodology.

## Out-of-scope use
- Decisions about real individuals.
- Credit, insurance, employment or any other regulated decision.
- Use as a probability of default.
- Deployment on populations whose data-generating process differs from the development data without recalibration and validation (see the external results below).

## Training data
- **Simulated:** 60,000 rows from the project simulator (seed 101). Labels are drawn from a known probability.
- **Kaggle:** 264,499 rows of the public Kaggle training file. Its labels are rule-based and synthetic.
- Details: `DATASET_CARD.md`.

## Evaluation data and performance (locked test, opened once)

| Metric | Simulated (n = 15,001) | Kaggle internal (n = 66,126) | Kaggle external shifted file (n = 64,374) |
|---|---|---|---|
| ROC-AUC [95% CI] | 0.667 [0.658, 0.675] (Bayes optimum 0.667) | 1.000 | 0.658 [0.655, 0.661] |
| Brier | 0.225 (optimum 0.225) | 0.0001 | 0.496 |
| ECE | 0.009 | 0.0001 | 0.495 |
| Mean \|p̂ − p_true\| | 0.013 | n/a | n/a |

The Kaggle internal score reflects deterministic labelling, not real-world skill (TDL-003).

## Calibration
Selected models were already well calibrated in distribution (`MODEL_CALIBRATION_REPORT.md`). Calibration breaks under distribution shift (external ECE 0.495) and under prevalence shift (stress ECE up to 0.33).

## Fairness
Descriptive diagnostics only (`MODEL_FAIRNESS_REPORT.md`):
- **Simulated:** gender and age gaps ≤ 0.005 in TPR and flag rate.
- **Kaggle:** large demographic-parity gaps (age 0.56, gender 0.19), driven by group-dependent labelling rules.

No legal compliance is claimed.

## Stability and monitoring requirements
- Monitor **score PSI and feature CSI weekly** against the stored reference bins (`reference_bins.json`). Warning at 0.10, alert at 0.25 (heuristics).
- When labels arrive, monitor AUC, ECE and observed vs predicted churn rate. Calibration is the first quantity to degrade (simulated stream: ECE 0.013 → 0.083 over 30 days, with AUC stable).

## Deployment eligibility (policy v2, Gates A–F)

| Scope | Simulated-track model | Kaggle-track model |
|---|---|---|
| In-distribution | PENDING_HUMAN_APPROVAL | PENDING_HUMAN_APPROVAL |
| Shifted population with evidence | stream day 30: **BLOCKED** | Kaggle external file: **BLOCKED** |
| Population without a sample | NOT_VERIFIED | NOT_VERIFIED |

Neither bundle is currently a champion: the demo approvals were revoked (`MODEL_APPROVAL_POLICY.md` §4). The Bayes AUC quoted above is a finite-sample reference on the same rows (95% CI 0.659–0.676); the population-level value is ≈ 0.670.

## Retraining policy
- **Triggers:** an alert from monitoring, or scheduled retraining.
- **Process:** a challenger is retrained on a recent window. A rolling window kept ECE at 0.024 vs 0.063 for a frozen model in the simulation-based backtest. The challenger must pass the blocking gate (`MODEL_APPROVAL_POLICY.md`) and receive a named human approval before becoming champion.
- **Rollback:** supported and tested.

## Limitations
See `MODEL_LIMITATIONS.md` and `KNOWN_LIMITATIONS.md`.
