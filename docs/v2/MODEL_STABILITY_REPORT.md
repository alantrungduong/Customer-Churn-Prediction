# Model Stability Report (PSI / CSI)

- **Code:** `monitoring/psi.py` (`fit_bins`, `psi`, `StabilityMonitor`), `monitoring/drift.py` (`drift_report`), `pipelines/post_model.py::stage_stability`.
- **Results:** `<track>/stability_summary.json`, `stability_feature_drift.csv`, `simulated/monitoring_stream_daily.csv`.
- **Reference artefacts:** `churn_v2/artifacts/<track>/reference_bins.json`.

## 1. Implementation

- PSI = Σ (a − e)·ln(a/e).
- **Reference bins are fixed:** deciles of the training split for numeric features and the score; observed levels for categoricals. They are stored and reused for every comparison.
- Outer edges are ±∞, so out-of-range values land in the end bins.
- Missing values get their own bin; unseen categories go to `__OTHER__`.
- Shares are floored at 1e-4, which keeps the index finite when a bin is empty.
- "CSI" is the same index per feature; "score PSI" is applied to the model output.
- **Thresholds** 0.10 / 0.25 are configurable industry heuristics, not statistical rules.
- Unit tests: identical data gives PSI ≈ 0; a 1-SD shift gives PSI > 0.25; missing / out-of-range / unseen-level cases work; bins remain fixed after use; scores saturated near 1.0 (regression test).

## 2. Results

| Track | Comparison (vs training split) | Score PSI | Features with major / moderate CSI | AUC drop | Status |
|---|---|---|---|---|---|
| Simulated | validation | 0.0009 | 0 / 0 | — | ok |
| Simulated | locked test | 0.0006 | 0 / 0 | — | ok |
| Kaggle | validation | 0.0001 | 0 / 0 | 0.000001 | ok |
| Kaggle | locked test | 0.00002 | 0 / 0 | 0.0000003 | ok |
| **Kaggle** | **external testing file** | **1.211 (major)** | **2 / 3** | **0.342** | **alert** |

**Kaggle external, per feature:**

| Feature | CSI | Status | KS / χ² (Bonferroni p) |
|---|---|---|---|
| support_calls | 0.381 | major | KS 0.293 (p ≈ 0) |
| payment_delay_days | 0.272 | major | KS 0.240 (p ≈ 0) |
| total_spend | 0.161 | moderate | KS 0.202 |
| contract_length | 0.109 | moderate | χ² 6,247 |
| age | 0.105 | moderate | KS 0.147 |
| tenure, usage, last_interaction, gender, subscription | ≤ 0.041 | stable | all p < 0.001, yet practically negligible |

Every feature is "statistically significant" (n ≈ 64k), but only 5 have material PSI. This is why alerts are based on PSI and not on p-values (TDL-014).

**Main finding.** Score PSI flags the external shift as major *without labels*. Once labels are available, they confirm the AUC drop from 1.000 to 0.658 and calibration collapse (ECE 0.495). The in-distribution splits are stable, as a correct random split should be.

See `DRIFT_MONITORING_REPORT.md` for the 30-day simulated stream.
