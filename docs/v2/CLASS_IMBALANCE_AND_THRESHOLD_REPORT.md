# Class Imbalance and Decision Threshold Report

- **Code:** `models/registry.py` (`make_sampler`, `class_weight_params`), `evaluation/threshold.py`.
- **Results:** `docs/v2/results/<track>/stage_imbalance.csv`, `threshold_choice.json`, `stage_threshold_grid.csv`.

## 1. Actual imbalance

| Dataset | Prevalence | Assessment |
|---|---|---|
| Kaggle training file | 0.567 | mild; the positive class is the majority |
| Kaggle testing file (external) | 0.474 | — |
| Simulated dev | 0.562 | mild |
| **Controlled experiment** (simulated, intercept −0.30, seed 303) | **0.127** | created deliberately to study imbalance; **not the natural distribution** |

## 2. Strategies (resampling only inside training data)

`none`, `class_weight` (balanced / `scale_pos_weight` / `auto_class_weights`), `random_over`, `random_under`, `SMOTENC` (handles the categorical columns). Samplers are imblearn pipeline steps, so `predict` never resamples. The validation, calibration and test splits are never resampled (test `test_selector_and_sampler_fit_on_training_fold_only`).

## 3. Results — simulated track (validation split, n = 14,999)

| Variant | Model | Strategy | ROC-AUC | PR-AUC | Brier | Mean predicted (true prevalence) | Recall@0.5 | F1@0.5 | F1 at F1-optimal threshold (thr) |
|---|---|---|---|---|---|---|---|---|---|
| natural | LR | none | 0.6765 | 0.7148 | **0.2230** | 0.562 (0.562) | 0.761 | 0.701 | 0.730 (0.36) |
| natural | LR | class_weight | 0.6765 | 0.7148 | 0.2261 | 0.506 | 0.633 | 0.658 | 0.730 (0.31) |
| natural | LR | SMOTENC | 0.6764 | 0.7146 | 0.2262 | 0.505 | 0.631 | 0.658 | 0.730 (0.29) |
| natural | LightGBM | none | 0.6759 | 0.7133 | 0.2233 | 0.562 | 0.766 | 0.703 | 0.730 (0.37) |
| controlled 12.7% | LR | none | **0.7141** | **0.2656** | **0.1032** | **0.128** (0.127) | 0.003 | 0.006 | **0.352** (0.18) |
| controlled 12.7% | LR | class_weight | 0.7140 | 0.2653 | 0.2166 | 0.449 | 0.695 | 0.338 | 0.352 (0.59) |
| controlled 12.7% | LR | random_under | 0.7136 | 0.2641 | 0.2181 | 0.450 | 0.694 | 0.336 | 0.352 (0.58) |
| controlled 12.7% | LR | SMOTENC | 0.7004 | 0.2561 | 0.2042 | 0.397 | 0.636 | 0.333 | 0.336 (0.53) |
| controlled 12.7% | LightGBM | none | 0.7118 | 0.2631 | 0.1031 | 0.128 | 0.002 | 0.003 | 0.349 (0.17) |
| controlled 12.7% | LightGBM | SMOTENC | 0.7124 | 0.2601 | 0.1042 | 0.145 | 0.027 | 0.051 | 0.345 (0.22) |

(The full table with all strategies is in `simulated/stage_imbalance.csv`.)

**Findings**
1. **No strategy materially improves ranking quality.** The largest gain is +0.0006 AUC (LightGBM + SMOTENC at 12.7% prevalence), well inside validation noise. ROC-AUC and PR-AUC are unchanged or worse. SMOTENC lowers LR AUC by 0.014 in the controlled setting.
2. **Re-weighting and resampling distort probabilities.** At 12.7% prevalence, class weighting raises the mean predicted probability to 0.45 and doubles the Brier score (0.103 → 0.217). The model is no longer a usable risk estimate unless it is recalibrated.
3. **The apparent benefit is a threshold effect.** The unweighted model with a lowered threshold (0.18) reaches the same best F1 (0.352) as every resampling strategy. "Low recall at 0.5" on imbalanced data is a threshold-choice problem, not a training-data problem.
4. **Recommendation:** train on the natural distribution, calibrate, and choose the threshold from costs on validation. Use resampling only when a model cannot otherwise learn the minority class. That situation did not occur here.

## 4. Kaggle track

Validation split, n = 66,124, prevalence 0.567.

| Model | Strategy | ROC-AUC | PR-AUC | Brier | F1@0.5 | Best F1 (threshold) |
|---|---|---|---|---|---|---|
| LR | none | 0.9601 | 0.9747 | 0.0751 | 0.9065 | 0.9065 (0.50) |
| LR | class_weight / over / under / SMOTENC | 0.9600 | 0.9746–0.9747 | 0.0753–0.0754 | 0.9051–0.9055 | 0.9065–0.9066 |
| LightGBM | all strategies | 1.0000 | 1.0000 | 0.0001–0.0003 | 0.9997–0.9999 | ≈1.0000 |

With 56.7% prevalence and near-deterministic labels, imbalance handling has no measurable effect. Resampling slightly worsens the Brier score. **Decision:** no resampling on either track.

## 5. Decision threshold (validation split, calibrated probabilities)

**Simulated track** (selected model: Logistic Regression, uncalibrated; cost assumption FN = 5 × FP):

| Threshold (rule) | Precision | Recall | Specificity | F1 | Share flagged | Expected cost per customer |
|---|---|---|---|---|---|---|
| **0.21 (min expected cost — chosen)** | 0.565 | 0.999 | 0.013 | 0.721 | 99.4% | **0.435** |
| 0.36 (max F1) | 0.593 | 0.949 | 0.165 | 0.730 | 89.9% | 0.509 |
| 0.50 (default) | 0.650 | 0.761 | 0.474 | 0.701 | 65.8% | 0.902 |
| 0.55 (Youden) | 0.679 | 0.660 | 0.601 | 0.670 | 54.6% | 1.129 |

**Interpretation.** For calibrated probabilities, the Bayes-optimal cost threshold is c_FP / (c_FP + c_FN) = 1/6 ≈ 0.17. The validation optimum of 0.21 is consistent with that. Because the base churn rate is 56% and the simulator's minimum churn probability is 0.05, contacting almost everyone is optimal under a 5:1 cost ratio. This is a property of the assumed costs, not of the model.

With a realistic contact-capacity constraint or a lower FN/FP ratio, the threshold moves up. At equal costs, the optimum is 0.5 on calibrated scores (verified analytically in `test_threshold_selection_objectives`). The threshold is therefore a business parameter, re-derived from the documented cost model, not a modelling constant.

**Kaggle track:** every rule selects 0.47 (F1 0.9999, expected cost 0.0005), because the scores are almost perfectly separated in-distribution.

Thresholds were selected on validation only. The locked test split was used once, afterwards (`test_access_log.jsonl`).
