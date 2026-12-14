# Dataset Card — Customer Churn Prediction V2

## 1. Datasets

### 1.1 Kaggle "Customer Churn Data" (public)
- **Source:** Kaggle dataset `mohamed444ashraf/customer-churn-data`, version 1, downloaded with `kagglehub` on 2026-12-10.
- **Files and SHA-256:**
  - `customer_churn_dataset-training-master.csv` — 440,833 rows × 12 columns — `a41be7b9…300fff7`
  - `customer_churn_dataset-testing-master.csv` — 64,374 rows × 12 columns — `330af932…d58a617`
- **Licence / redistribution:** not verified by this project. **The data is therefore not committed to the repository.** Users download it themselves; checksums are enforced by `churn_v2.data.sources.load_kaggle`.
- **Provenance link to the legacy pipeline:** the legacy `data-pipeline/data/raw/train_period_1.csv` (44,084 rows) is exactly the first 1/10 of the training file (`numpy.array_split`). Its MD5 `d8718bf8eda8959b20750e853ce20bc9` matches the legacy DVC pointer.
- **Unit of observation:** one customer snapshot (one row per `CustomerID`). There are no timestamps, observation windows or outcome windows.
- **Target:** `Churn` (0/1). The dataset does not document how or when churn was measured.
- **Nature of the data (finding of this project):** the training file is consistent with synthetic, rule-based labelling. On the V2 training split, each of these rules has a churn rate of 100%: contract = Monthly; support calls > 5; payment delay > 20; total spend < 500; age > 50. These rules cover 51% of rows (`results/eda/kaggle__rule_purity.csv`). In the testing file the same rules give churn rates of only 52–77%, its prevalence is 47.4% versus 56.7%, and support_calls has a PSI of 0.38. The two files follow **different** data-generating rules.
- **Customer IDs:** IDs overlap numerically between the two files (62,995 shared values), but matched rows agree on Age only 2% of the time. They are **not** the same customers, and the ID is not used as a key across files.

### 1.2 Simulated churn data (project-generated)
- **Generator:** `churn_v2.data.sources.generate_simulated`. It is statistically equivalent to the legacy `data-simulator/simulate.py`, but not bit-identical, because the random-number calls are vectorised.
- **Mechanism:** independent uniform/categorical features; `p_true = clip(0.18 + 0.30·calls/10 + 0.20·delay/30 + 0.15·(1 − usage/30) + contract_bonus + 0.10·(1 − min(tenure,36)/36), 0.05, 0.95)`; `churned ~ Bernoulli(p_true)`.
- **Signal features:** support_calls, payment_delay_days, usage_frequency, contract_length, tenure_months. **Noise features:** age, gender, subscription_type, total_spend, last_interaction_days.
- **Why it is used:** the true probability is known, so calibration can be measured against truth and feature-selection methods can be checked for recovering the true signal set. The theoretical performance ceiling (Bayes AUC ≈ 0.67) is known.
- **Limitations:** it is not real customer behaviour; there are no feature correlations or temporal dynamics beyond the injected drift.

## 2. Dataset roles (strict separation)

See `EXPERIMENTAL_PROTOCOL.md` §1. The Kaggle testing file is external evaluation only. Simulated data is never mixed with Kaggle data. The monitoring stream is used only for monitoring and simulation-based backtesting.

## 3. Versioning and lineage

| Artifact | Location | Fingerprint |
|---|---|---|
| Raw Kaggle files | user cache or `CHURN_V2_KAGGLE_DIR` | SHA-256 above (enforced) |
| Dataset manifest | `docs/v2/results/dataset_manifest.json` | content SHA-256 per dataset |
| Split manifests | embedded in the dataset manifest and in `churn_v2/data/<track>/dev/split_manifest.json` | ids SHA-256 + content SHA-256 per split |
| Model bundles | `churn_v2/artifacts/<track>/final_bundle.joblib` (+ `.json` sidecar) | contains the split manifest and lineage (git commit, package versions) |

Rebuild everything with `python -m churn_v2.pipelines.prepare_data`. The output is deterministic; the content hashes in the manifest are reproduced.

## 4. Intended use

The data supports a methodology demonstration and portfolio project: leakage-safe modelling, calibration, monitoring and governance. It is **not** representative of any real company's customers. It must not be used to make decisions about real people, and it is not a credit-risk dataset.
