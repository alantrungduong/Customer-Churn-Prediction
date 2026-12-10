# Feature Selection Report

- **Code:** `churn_v2/src/churn_v2/features/selection.py`.
- **Results:** `docs/v2/results/<track>/stage_features.csv`.
- **Protocol:** each selector is a pipeline step, so it is re-fitted on every training fold of a 5-fold stratified CV and never sees validation or test rows. Selected sets are recorded per fold, and stability is the mean pairwise Jaccard similarity across folds. The "raw features" column maps one-hot columns back to their source variable.

## 1. Methods

| Family | Method | Implementation |
|---|---|---|
| Filter | Variance threshold | `VarianceThreshold(1e-4)` |
| Filter | Correlation elimination | `CorrelationFilter(|Spearman ρ| > 0.9)`, greedy, deterministic |
| Filter | Mutual information | `SelectKBest(mutual_info_classif, k=10)` |
| Wrapper | RFECV | `RFECV(StandardScaler + LogisticRegression, cv=3, scoring=roc_auc)` |
| Embedded | L1 logistic regression | `SelectFromModel(StandardScaler + LR(penalty=l1, C=0.05))` |
| Embedded | Tree importance | `SelectFromModel(ExtraTrees, threshold=mean)` |
| Post-hoc (not a selector) | Permutation importance, SHAP | see `EXPLAINABLE_AI_REPORT.md` |

## 2. Simulated track — recovery of the known signal set

True signal = {support_calls, payment_delay_days, usage_frequency, tenure_months, contract_length}. The other five raw features are pure noise.

| Selector (raw features, LR pipeline) | Mean # transformed cols | Raw features selected (union over folds) | Signal recovered | Noise kept | Jaccard stability | CV AUC |
|---|---|---|---|---|---|---|
| none | 15 | all 10 | 5/5 | 5 | — | 0.6687 |
| variance | 15 | all 10 | 5/5 | 5 | 1.00 | 0.6687 |
| correlation | 14 | all 10 (drops one redundant one-hot column) | 5/5 | 5 | 1.00 | 0.6687 |
| mutual information (k = 10) | 10 | all 10 across folds | 5/5 | 5 | **0.54** | 0.6644 |
| RFECV | 6.6 | signal + **age** | 5/5 | 1 | 0.87 | 0.6687 |
| **L1 logistic** | 6.0 | **exactly the 5 signal features** | **5/5** | **0** | **1.00** | **0.6687** |
| tree importance | 4.2 | misses tenure_months | 4/5 | 0 | 0.92 | 0.6582 |

**Findings**
- L1 regularisation recovers the true support exactly and stably, with no loss of AUC (0.6687, the same as using all features). This holds because the true model is additive and the noise features are independent.
- The tree-importance selector with a "mean" threshold is too aggressive. It drops a weak but real signal (tenure) and loses 0.010 AUC.
- MI selection is unstable (Jaccard 0.54) and admits noise. This matches the estimator bias documented in `STATISTICAL_ANALYSIS_REPORT.md` §4.
- No selector improves CV AUC over the full set. Selection here buys **parsimony and interpretability, not accuracy**.

## 3. Kaggle track

| Selector | LR CV AUC | LightGBM CV AUC | Raw features kept (L1/tree: union over folds) | Stability |
|---|---|---|---|---|
| none | 0.9602 | 0.99998 | 10 | — |
| variance / correlation | 0.9602 | 0.99998 / 0.99997 | 10 | 1.00 |
| mutual information | 0.9597 | 0.9982 | 7 | 1.00 |
| RFECV | 0.9602 | 0.99997 | 10 | 0.94 |
| L1 | 0.9497 | 0.9709 | contract, payment_delay, support_calls, total_spend | 1.00 |
| tree | 0.9525 | 0.9862 | + age | 0.92 |

**Findings**
- Aggressive selectors (L1, tree) keep the dominant rule variables but remove `age`, `gender` and `last_interaction_days`, which still matter for the residual rules (e.g. age > 50). AUC drops by 1–3 points for LightGBM.
- The full feature set is best or tied on both models.

## 4. Decision

**Keep the full raw feature set** for both tracks, since no selector improves validation performance. For a linear model in a regulated setting, the L1-selected set is a defensible parsimonious alternative on data like the simulated track, where it costs 0.0000 AUC. On Kaggle-like data it costs about 0.01 AUC.

## 5. Cost

On the 60k Kaggle subsample, per 5-fold CV run: variance / correlation ≈ 1–9 s; L1 ≈ 2–20 s; tree ≈ 6–16 s; MI ≈ 16–39 s; RFECV ≈ 11–54 s.
