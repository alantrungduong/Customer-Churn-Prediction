# Reproducibility Guide

## 1. Environment

```bash
# from the repository root
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e "churn_v2[dev,spark,tracking]"
# Linux/macOS: .venv/bin/python instead of .venv/Scripts/python.exe
```

- Pinned for portability: `xgboost==2.1.4` and `duckdb==1.1.3` (see TDL-007).
- Reference machine: Windows 11, AMD Ryzen 5 5500U (6C/12T), 23.3 GB RAM, Python 3.11.6, Java 17 (needed only for PySpark).
- Each model bundle stores the exact package versions in `metadata.lineage.environment`.

## 2. Data

```bash
# Option A: let the pipeline download the public Kaggle dataset
CHURN_V2_ALLOW_DOWNLOAD=1 python -m churn_v2.pipelines.prepare_data
# Option B: point to an existing copy of the two CSV files
CHURN_V2_KAGGLE_DIR=/path/to/files python -m churn_v2.pipelines.prepare_data
```

The loader refuses files whose SHA-256 differs from `config.KAGGLE_SHA256`. Re-running reproduces the content hashes stored in `docs/v2/results/dataset_manifest.json`.

## 3. Full campaign (sequential; about 1.5–2.5 h on the reference laptop)

```bash
python -m churn_v2.pipelines.run_eda
for t in simulated kaggle; do
  python -m churn_v2.pipelines.experiments --track $t --stage all     # baseline .. final
  python -m churn_v2.pipelines.post_model  --track $t --stage all     # explain, stability, stress, temporal, figures
  python -m churn_v2.governance.mlflow_adapter --track $t             # MLflow lineage + gate + registry demo
done
python churn_v2/spark/spark_pipeline.py                               # needs Java
```

## 4. Determinism

| Source of randomness | Control |
|---|---|
| Splits | `GLOBAL_SEED = 20261210` (+ stage offset), stored in manifests |
| Simulated data | seeds 101 (dev), 202 (stream), 303 (controlled prevalence) |
| Models / CV / Optuna | `random_state` / `random_seed` = global seed; TPE sampler seeded |
| Bootstrap | seeded `numpy.random.default_rng` |

Known non-determinism:
- Optuna `timeout` budgets depend on wall-clock speed. On a slower machine fewer trials may complete, and the best parameters may differ. Trial counts are recorded in `stage_hpo.csv`.
- Multi-threaded tree libraries can produce tiny floating-point differences across machines.

## 5. Tests

```bash
cd churn_v2 && python -m pytest tests -q            # unit + integration (Spark test skipped if Java missing)
python -m pytest ../serving_pipeline/tests -q
cd ../model_pipeline && PYTHONPATH=. python -m pytest src/tests -q
```

## 6. Verifying a result file

Every number in the V2 reports comes from a file in `docs/v2/results/`. Large artefacts (bundles, predictions) live in `churn_v2/artifacts/` and are not committed; regenerate them with section 3.
