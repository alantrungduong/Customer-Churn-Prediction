# Model Approval Policy

Implemented in `churn_v2/src/churn_v2/governance/promotion.py` and tested in `churn_v2/tests/unit/test_monitoring_governance_serving.py`. The legacy MLflow path follows the same rules in `infra/docker/airflow/dags/churn_retraining_dag.py` and `model_pipeline/src/scripts/register_model.py`.

## 1. States

```
candidate --(automated gate)--> rejected
                         \----> pending_human_approval (alias: challenger)
pending_human_approval --(named reviewer approves)--> approved
approved --(promote)--> champion        champion --(rollback)--> previous champion
```

- The automated pipeline can **never** set `champion`.
- Drift alerts can trigger *retraining a challenger*. They never trigger promotion.

## 2. Blocking gate criteria (default `GatePolicy`)

All criteria are evaluated on the **validation** split (selection data), never on the locked test split:

| Criterion | Default | Rationale |
|---|---|---|
| ROC-AUC ≥ | 0.70 | minimum useful ranking quality. Track-specific values are set in `MODEL_VALIDATION_REPORT.md`; the simulated track's Bayes ceiling is about 0.67, so its policy uses 0.60 |
| ECE ≤ | 0.05 | probabilities are consumed as risk estimates |
| Data validation passed | required | no promotion on data that fails schema or domain checks |
| Score PSI vs reference ≤ | 0.25 | candidate scored on a population comparable to its reference |
| AUC gain over champion ≥ | 0.0 (optional: paired-bootstrap significant) | a challenger must not be worse than the champion |

Any failed criterion → `rejected`, registration is blocked, and the event is written to the audit trail.

## 3. Human approval

The reviewer checks the model card, the validation report, calibration, fairness diagnostics and the stability report. The reviewer's name and note are recorded (`LocalModelRegistry.approve`). For the MLflow path, the reviewer sets the tag `approved_by` before running `register_model.py promote`.

## 4. Audit trail and rollback

- Append-only JSONL with `gate_decision`, `registration_blocked`, `registered`, `approved`, `promoted` and `rolled_back` events.
- `rollback()` restores the previous champion and records it.

## 5. Use of the locked test split

The test split is used once, to report the selected model's final performance. It is **not** a repeated promotion gate. Re-using it for every challenger would turn it into a tuning set.
