# Hyperparameter Optimization Report

- **Code:** `models/training.py::optimise` (Optuna TPE, seeded) and `models/registry.py::search_space`.
- **Results:** `docs/v2/results/<track>/stage_hpo.csv`, `hpo_trials_<model>.csv`, `hpo_best_params.json`.

## 1. Protocol (fixed before running)

- **Objective:** maximise mean 3-fold stratified CV ROC-AUC on the **training split only**. The validation, calibration and test splits are not passed to `optimise`.
- **Budget per model:**
  - Simulated: 25 trials or 420 s.
  - Kaggle: 10 trials or 240 s, on a 60k stratified subsample of the training split.
- **Execution:** the two tracks ran concurrently (6 threads each). Because budgets are wall-clock bounded, contention could reduce the number of trials. The completed trial counts are recorded below; every model completed its full trial budget.

## 2. Search spaces

| Model | Parameters (range) |
|---|---|
| Logistic Regression | C ∈ [1e-3, 1e2] log |
| Decision Tree | max_depth 2–16; min_samples_leaf 5–500 log; criterion {gini, entropy} |
| Random Forest | n_estimators 100–400 (step 50); max_depth 4–20; min_samples_leaf 1–200 log; max_features {sqrt, log2, 0.5} |
| XGBoost | n_estimators 100–600; max_depth 2–8; learning_rate 0.01–0.3 log; subsample 0.5–1; colsample_bytree 0.5–1; min_child_weight 1–50 log; reg_lambda 1e-3–10 log |
| LightGBM | n_estimators 100–600; num_leaves 7–127 log; learning_rate 0.01–0.3 log; min_child_samples 5–300 log; colsample_bytree 0.5–1; reg_lambda 1e-3–10 log |
| CatBoost | iterations 100–600; depth 3–8; learning_rate 0.01–0.3 log; l2_leaf_reg 1–20 log |

## 3. Results

| Track | Model | Trials | Default CV AUC | Tuned CV AUC | Gain | HPO time (s) | Tuned val AUC | Key tuned params |
|---|---|---|---|---|---|---|---|---|
| Simulated | LR | 25 | 0.6686 | 0.6686 | 0.0000 | 14 | 0.6765 | C = 0.50 |
| Simulated | Decision Tree | 25 | 0.6510 | 0.6545 | +0.0035 | 26 | 0.6653 | depth 16, min_leaf 437 |
| Simulated | Random Forest | 25 | 0.6644 | 0.6654 | +0.0010 | 378 | 0.6746 | 400 trees, min_leaf 148 |
| Simulated | XGBoost | 25 | 0.6591 | 0.6685 | **+0.0094** | 80 | 0.6765 | depth 2, lr 0.022, min_child_weight 41 |
| Simulated | LightGBM | 25 | 0.6607 | 0.6680 | +0.0073 | 184 | 0.6762 | 9 leaves, lr 0.020 |
| Simulated | CatBoost | 25 | 0.6641 | 0.6688 | +0.0047 | 399 | 0.6767 | depth 4, lr 0.010 |
| Kaggle | LR | 10 | 0.9602 | 0.9602 | 0.0000 | 6 | 0.9601 | — |
| Kaggle | Decision Tree | 10 | 0.9866 | 0.9993 | **+0.0127** | 7 | 0.9998 | — |
| Kaggle | Random Forest | 10 | 0.99977 | 1.00000 | +0.0002 | 95 | 1.0000 | — |
| Kaggle | XGBoost / LightGBM / CatBoost | 10 | ≈1.0000 | ≈1.0000 | ≈0 | 88–131 | 1.0000 | — |

## 4. Findings

- On the simulated track, HPO consistently pushed the boosting models toward **low-capacity** settings: shallow trees, small learning rates, strong child-weight regularisation. This is exactly what a near-additive, noisy problem requires. After tuning, boosting closes the gap to LR. Tuned CatBoost is nominally higher (CV 0.6688 vs 0.6686; validation 0.67666 vs 0.67652), but the difference is not statistically significant (paired bootstrap, `MODEL_COMPARISON_REPORT.md`).
- The true probability p_true has the best expected ranking (population AUC ≈ 0.670, estimated on 1M simulated rows). On any finite sample, its AUC is itself an estimate (0.6775 on validation, 0.6674 on test) that a fitted model can match or occasionally exceed by chance (`results/metric_verification.json`), so gains are small by construction. Tuning is worthwhile for trees, not for LR.
- On Kaggle, HPO helps only the single decision tree (+0.013, by allowing deeper rule-matching splits). The ensembles are already at the ceiling.
- Full trial histories are in `hpo_trials_<model>.csv` (parameters, value, CV SD, duration).
