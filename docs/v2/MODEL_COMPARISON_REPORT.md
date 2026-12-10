# Model Comparison Report

- **Selection rule (pre-registered, TDL-005):** maximise validation ROC-AUC. Any model whose paired-bootstrap ΔAUC 95% CI versus the leader includes 0 is considered tied. Ties are broken by minimum validation log loss, then fit time. Accuracy and training F1 are not used.
- **Results:** `docs/v2/results/<track>/stage_select_validation.csv`, `stage_select_paired_bootstrap.csv`, `selection.json`, `docs/v2/results/MODEL_COMPARISON.csv`.

## Simulated track (validation n = 14,999)

| Model (tuned) | Val AUC | Val log loss | Fit (s) | ΔAUC vs leader, 95% CI | Tied? |
|---|---|---|---|---|---|
| CatBoost (leader) | 0.67666 | 0.63681 | 6.9 | — | — |
| XGBoost | 0.67654 | 0.63719 | 2.1 | 0.0001 [−0.0004, 0.0006] | yes |
| **Logistic Regression** | 0.67652 | **0.63641** | **0.15** | 0.0001 [−0.0010, 0.0013] | yes |
| LightGBM | 0.67622 | 0.63728 | 1.1 | 0.0004 [−0.0003, 0.0012] | yes |
| Random Forest | 0.67455 | 0.63804 | 8.9 | 0.0021 [0.0006, 0.0036] | no (worse) |
| Decision Tree | 0.66533 | 0.64344 | 0.35 | 0.0113 [0.0081, 0.0151] | no (worse) |

**Selected: Logistic Regression.** It is statistically tied for the best AUC, and it has the best log loss, the fastest fit, the smallest size and is the most interpretable. CatBoost's nominal lead (+0.0001 AUC) is not significant.

## Kaggle track (validation n = 66,124)

| Model (tuned) | Val AUC | Val log loss | Fit (s) | Tied with leader? |
|---|---|---|---|---|
| Random Forest (leader) | 1.000000 | 0.00328 | 62.0 | — |
| LightGBM | 0.999999 | 0.00156 | 16.3 | yes |
| CatBoost | 0.999999 | 0.00123 | 21.2 | yes |
| **XGBoost** | 0.999999 | **0.00081** | 8.8 | yes |
| Decision Tree | 0.999776 | 0.00952 | 2.5 | no |
| Logistic Regression | 0.960096 | 0.24205 | 1.2 | no |

**Selected: XGBoost** (tie on AUC, best log loss). In-distribution differences between the ensembles are immaterial.

## Stability across folds

CV AUC standard deviations are 0.0017–0.0026 on the simulated track and ≤ 0.002 on Kaggle (`stage_baseline.csv`). Rankings among the tied models are not stable enough to declare a winner from a single seed. That is why ties are resolved by secondary criteria rather than by the point estimate.

## What this comparison does *not* show

Neither selected model was compared on the external Kaggle file during selection. The external file was evaluated only once, in `final`. The selected Kaggle model generalises poorly under shift (`MODEL_EVALUATION_REPORT.md`). This is a property of the data-generating shift and is not detectable from in-distribution validation.
