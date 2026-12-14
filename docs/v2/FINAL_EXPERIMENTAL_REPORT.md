# Final Experimental Report

- **Protocol:** `EXPERIMENTAL_PROTOCOL.md`, fixed before final evaluation.
- **Commit of the code that produced the results:** recorded in each bundle (`metadata.lineage.git`) and as the MLflow tag `git_commit`.
- **Runtime:** sequential and parallel stages on a Ryzen 5 5500U, 2026-12-10. Per-stage times are in `churn_v2/artifacts/logs/*.log` (local).

## Campaign summary

| Experiment group | Result files | Headline result |
|---|---|---|
| Baseline comparison (7 models incl. Dummy) | `<track>/stage_baseline.csv` | Simulated: all non-dummy models within 0.016 AUC of the ceiling; LR best CV AUC 0.669. Kaggle: ensembles at AUC ≈ 1.0 (rule-labelled data) |
| Feature-engineering ablation | `<track>/stage_features.csv` | +0.0135 AUC for LR on Kaggle; no gain for trees or on simulated data → not adopted (pre-registered rule) |
| Feature selection (6 selectors, inside CV) | same | L1 recovers exactly the 5 true signal features, stability 1.00, no AUC loss; MI unstable (Jaccard 0.54); no selector beats the full set |
| Class imbalance (5 strategies + controlled 12.7% prevalence) | `<track>/stage_imbalance.csv` | No strategy materially improves AUC / PR-AUC (max +0.0006); weighting doubles the Brier score at 12.7% prevalence; threshold moving gives the same best F1 |
| HPO (Optuna, fixed budgets) | `<track>/stage_hpo.csv`, `hpo_trials_*.csv` | Simulated boosting +0.005 to +0.009 CV AUC (toward low capacity); LR unchanged; Kaggle only the decision tree gains |
| Model selection (paired bootstrap) | `<track>/selection.json` | Simulated: LR (tied with CatBoost/XGBoost/LightGBM; best log loss). Kaggle: XGBoost |
| Calibration comparison | `<track>/stage_calibration.csv` | `none` kept for both selected models; isotonic over-fits (worse MAE vs truth); sigmoid fixes under-confident RF |
| Threshold analysis | `<track>/threshold_choice.json`, `stage_threshold_grid.csv` | Cost-optimal 0.21 (simulated, consistent with the theoretical 1/6); 0.47 (Kaggle) |
| **Final locked test** | `<track>/final_results.json` | **Simulated AUC 0.6668 [0.658, 0.675] vs Bayes 0.6674; Brier 0.2254 vs 0.2251; ECE 0.009; MAE vs truth 0.013** |
| **External shift (Kaggle)** | `kaggle/final_results.json` | **AUC 0.658, ECE 0.495, mean predicted 0.969 vs 0.474 observed** |
| Segment / fairness | `<track>/final_segments_test.csv`, `final_fairness_test.json` | Simulated gender/age gaps ≤ 0.005; Kaggle large demographic-parity gaps from rule-based labels |
| Explainability (SHAP, permutation, PDP/ICE, coefficients) | `<track>/explain_*` | Simulated explanations recover the true generating formula; Kaggle explanations recover the labelling rules |
| Stability (PSI/CSI) | `<track>/stability_*` | Internal splits stable (score PSI ≤ 0.001); external: score PSI 1.21, alert |
| Drift stream (30 simulated days) | `simulated/monitoring_stream_daily.csv` | First alert on day 6; negative control never alerts; AUC stable while ECE rises 0.013 → 0.083 |
| Stress tests (14 scenarios) | `<track>/stress_tests.csv` | Loud failure on missing inputs; calibration degrades under covariate/prevalence shift |
| Temporal backtest (simulation-based) | `simulated/temporal_backtest.csv` | Rolling window keeps ECE 0.024 vs 0.063 frozen (last 5 days) |
| Governance | `<track>/governance_run.json` | Gate (real data-validation result, score PSI, champion comparison when a champion exists) → challenger in a file-based `LocalModelRegistry` → approval → champion → rollback, exercised in one scripted demo run (`reviewer="repository-owner (demo)"`, not a real human review); MLflow (local file store) runs carry dataset/split hashes and the git commit |
| SQL / PySpark parity | `sql/sql_pandas_parity.json`, `spark_pipeline_results.json` | SQL max diff 0.0; Spark max diff 8.9e-16; Spark 20–40× slower than pandas at this size |
| Serving benchmark | `serving_benchmark_*.json` | In-process p50 23–26 ms; 1,000-record batch 0.09–0.12 s |

## Negative and null results (reported deliberately)

- Engineered features, feature selection, resampling and calibration did **not** improve the selected models. In each case the reason is understood: an additive data-generating process, a near-balanced target, or models that were already calibrated.
- Gate metrics computed on in-distribution validation did **not** catch the external failure.
- No accuracy / F1 > 0.80 target was pursued. On the simulated track, accuracy at 0.5 is 0.628, which is the theoretical regime for this noise level.

## Protocol adherence

- `test_access_log.jsonl` contains exactly one `final_evaluation` access per track.
- No decision rule, split or budget was changed after `final` ran.
- **Provenance (audit F-09):** the modelling stages and the bundles ran from commit `a0bba1b` plus uncommitted work-in-progress, so the bundles record `git dirty = True`. The diff from that state to the release under `churn_v2/src` is small: a PSI label fix, the governance adapter and audit fixes. None of it touches training, calibration, thresholding or scoring. The independent audit re-scored the saved simulated bundle and reproduced the reported test metrics exactly. Stability and governance were re-run from a clean committed tree (`eb11690` + docs commit). Exact dependency versions are in `churn_v2/requirements-lock.txt`.
- One code fix was made after `final`: PSI bin-label uniqueness. It affected the governance stage only, not any model result, and a regression test was added.
