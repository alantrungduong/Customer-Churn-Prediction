# Experimental Protocol — Customer Churn Prediction V2

This protocol was fixed **before** the final test evaluation. The locked test split was opened only by `stage_final`, through `TestSetGuard`. The access log is in `docs/v2/results/<track>/test_access_log.jsonl`.

## 1. Datasets and roles

| Dataset | Rows | Role | May influence decisions? |
|---|---|---|---|
| Kaggle training file (`kaggle_train`) | 440,832 (after dropping 1 fully-empty row) | Track K development data | yes, via train/validation/calibration splits only |
| Kaggle testing file (`kaggle_test`) | 64,374 | Track K **external distribution-shift evaluation** | **no** — evaluated once in `stage_final` |
| Simulated development (`simulated_dev`, seed 101) | 100,000 | Track S development data with known `p_true` | yes, via splits only |
| Simulated monitoring stream (seed 202) | 150,000 (30 days × 5,000) | monitoring, stress and simulation-based backtesting | no model selection |

The datasets are never concatenated. The simulator cannot overwrite any scientific dataset: it writes to its own files, and the legacy Airflow export to `processed_churn_data.parquet` is not read by V2.

## 2. Splits (per track)

Stratified on the target, seed `20261210`, sequential `StratifiedShuffleSplit`:

| Split | Share | Used for |
|---|---|---|
| train | 60% | model fitting; K-fold CV; Optuna HPO; feature selection inside CV pipelines; resampling inside training folds |
| validation | 15% | early stopping (boosting); feature-set, model, calibration-method and threshold selection; promotion-gate metrics |
| calibration | 10% | fitting Platt / isotonic calibrators only |
| test (locked) | 15% | final, one-time evaluation |

Integrity controls (all tested):
- unique ids, so no row or customer leakage (`assert_disjoint`)
- a content-hash manifest per split, so any modification is detected (`load_split(verify=True)`)
- `TestSetGuard`, which raises if the test set is requested for HPO, feature selection, threshold selection or calibration

**Group-aware splitting:** not required, because every customer appears exactly once (verified in `data_quality.json`).
**Chronological / out-of-time splitting:** not possible on the Kaggle files (no timestamps). It is done only on the simulated stream, and labelled simulation-based.

**Pre-existing exposure of the Kaggle testing file.** The legacy notebook `advanced_preprocessed.ipynb` concatenated both Kaggle files for exploration, but no legacy model was tuned on the testing file. In V2 the testing file is used for no decision. It is therefore an external evaluation set from the V2 point of view. Exploratory exposure by earlier team members cannot be ruled out, and this is disclosed in KNOWN_LIMITATIONS.

## 3. Pipeline (fold-safe)

`FeatureEngineer (row-wise) → [sampler] → ColumnTransformer(impute, scale, one-hot) → [selector] → estimator`

Every learnt statistic (imputation medians, scaler moments, one-hot vocabulary, selector scores, resampling) is fitted inside `fit` on the rows supplied, which means on training folds during CV and on the training split for final models.

## 4. Stages and decision rules

| Stage | Data | Decision rule (pre-registered) |
|---|---|---|
| baseline | train (5-fold CV) + validation | descriptive; includes `DummyClassifier(prior)` |
| features | train (5-fold CV) | engineered features kept only if CV AUC improves by > 1 CV-SD for both LR and LightGBM; selectors compared on CV AUC, size, Jaccard stability |
| imbalance | train → validation | descriptive; resampling inside training data only; controlled low-prevalence experiment on simulated data labelled as such |
| hpo | train (3-fold CV) | Optuna TPE, seed fixed, maximise mean CV ROC-AUC; budgets fixed in advance (TDL-016) |
| select | validation | max ROC-AUC; models whose paired-bootstrap ΔAUC CI includes 0 are tied → min log loss → min fit time |
| calibrate | fit on calibration, compare on validation | min validation log loss; keep "none" unless improvement > 0.001 |
| threshold | validation | minimise expected cost (FN = 5 × FP); F1 / Youden / 0.5 reported |
| final | test (once) + external (once) | report only; no change allowed afterwards |

## 4b. Known optimism of validation metrics

A single validation split serves early stopping, model selection, calibration-method choice and threshold choice. Validation metrics, and especially the validation AUC of boosting models and `f1@opt`, are therefore optimistically biased estimates. Only the locked test (and the external set) gives unbiased final estimates. An inner early-stopping split carved from train would remove part of this bias; it is listed as a possible improvement.

## 5. Metrics

- **Primary:** ROC-AUC.
- **Secondary:** PR-AUC, Gini, KS (discrimination), log loss, Brier, ECE, calibration intercept/slope.
- **Threshold-dependent:** precision, recall, specificity, F1, balanced accuracy, MCC, at the operating threshold and at 0.5.
- **Uncertainty:** CV mean ± SD; stratified bootstrap 95% CIs (500 resamples) on test/external; paired bootstrap for model comparison.
- **Operational:** fit time, single-row latency (in-process), serialized model size.

**KS:** `ks_discrimination` (max TPR − FPR of the model score) is a discrimination statistic. The KS two-sample test in `monitoring/drift.py` is a distribution-shift test. These are two different quantities.

## 6. What would invalidate results

Any change to splits, decision rules or budgets after `stage_final` has run. If such a change is ever needed, the test results must be reported as "post-hoc" and the protocol version bumped.
