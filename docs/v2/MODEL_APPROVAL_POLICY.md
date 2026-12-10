# Model Approval Policy (v2 — Gates A–F)

- **Implementation:** `churn_v2/src/churn_v2/governance/policy.py` (gates) and `governance/deployment_review.py` (application).
- **Registry:** `governance/promotion.py` (`LocalModelRegistry`, which supports revocation).
- **Regression tests:** `churn_v2/tests/unit/test_deployment_policy.py`.
- **Latest review results:** `docs/v2/results/<track>/deployment_review.json`.

## 1. Why v2: the Kaggle case study

All six Kaggle candidates passed the v1 validation gate. The selected model then failed on the external Kaggle testing file: ROC-AUC 0.658, ECE 0.495, mean predicted 0.969 vs observed 0.474. The v1 gate answered *"is this the best candidate on in-distribution validation data?"*. It never asked *"is there evidence this bundle is fit to serve the population it will see?"*. Policy v2 separates the two questions.

| Concept | Question it answers | Evidence |
|---|---|---|
| In-distribution validation | How well does the model rank/calibrate on data from the development distribution? | validation split |
| External distribution shift | Does the target population look like the development data? | score PSI / feature CSI on a target sample (labels not needed) |
| Discrimination | Can it rank churners above non-churners? | AUC, Gini, KS, PR-AUC |
| Calibration | Are the probabilities numerically right? | ECE, Brier, slope / intercept |
| Robustness | Does it fail loudly and stay stable under perturbation? | missing-input handling, stress tests, segments |
| **Selection eligibility** | May it be *chosen* among candidates? | Gates B + C on validation |
| **Deployment eligibility** | May this bundle *serve a given scope*? | Gates A–F, **per population scope** |

## 2. Gates (all thresholds are policy constants set before the review; none were tuned to make a model pass)

| Gate | Checks | Default limits and rationale |
|---|---|---|
| **A — Data quality** | splits disjoint; schema/domain validation on every split; bundle feature schema = canonical; bundle trained on the verified split manifest; locked test opened once for evaluation and only for allowed purposes | binary checks |
| **B — Discrimination** (validation) | AUC ≥ min; AUC 95% bootstrap CI lower bound > 0.5 (beats random / Dummy); Gini > 0; KS ≥ min; PR-AUC > prevalence | Kaggle AUC ≥ 0.70, KS ≥ 0.20. Simulated AUC ≥ 0.60, KS ≥ 0.15, because the population Bayes AUC of the simulator is ≈ 0.67 and a 0.70 floor would block even the true data-generating model |
| **C — Calibration** (validation) | ECE ≤ 0.05; Brier < no-skill Brier p(1−p); slope ∈ [0.8, 1.25]; \|intercept\| ≤ 0.20 | conventional tolerance bands for a well-calibrated model |
| **D — Stability and robustness** | score PSI validation vs train ≤ 0.10; every segment with n ≥ 200: AUC > 0.5 and ECE ≤ 0.10 (no adequately sized segment → NOT_VERIFIED); missing input rejected in strict mode; **target scope:** score PSI ≤ 0.25, max feature CSI ≤ 0.25, and AUC ≥ min and ECE ≤ max when labels exist; **no target sample → NOT_VERIFIED** | PSI 0.10 / 0.25 are industry heuristics (documented as such) |
| **E — Deployment reliability** | artifact SHA-256 matches the registered checksum; reload predictions identical; raw probability equals pipeline output; calibrator serialized with declared method; probabilities in [0, 1]; invalid input raises | binary / tolerance 1e-12 |
| **F — Human approval** | approval by a **named** reviewer (placeholders such as "(demo)" rejected); audit trail records gate decision and approval; rollback target available (or explicitly first champion) | — |

**Decision precedence:**
1. Any FAIL in A–E → **BLOCKED**.
2. Otherwise, any NOT_VERIFIED in A–E → **NOT_VERIFIED**.
3. Otherwise, if F is not PASS → **PENDING_HUMAN_APPROVAL**.
4. Otherwise → **ELIGIBLE**.

Only ELIGIBLE bundles may be promoted to `champion` for that scope.

## 3. Current status (review of 2026-12-10)

| Track / scope | A | B | C | D | E | F | Deployment eligibility |
|---|---|---|---|---|---|---|---|
| Kaggle / in-distribution | PASS | PASS | PASS | PASS | PASS | FAIL | **PENDING_HUMAN_APPROVAL** |
| Kaggle / external population (Kaggle testing file) | PASS | PASS | PASS | **FAIL** (score PSI 1.21, max CSI 0.38, AUC 0.658, ECE 0.495) | PASS | FAIL | **BLOCKED** |
| Kaggle / unseen population (no sample) | PASS | PASS | PASS | NOT_VERIFIED | PASS | FAIL | **NOT_VERIFIED** |
| Simulated / in-distribution | PASS | PASS | PASS | PASS | PASS | FAIL | **PENDING_HUMAN_APPROVAL** |
| Simulated / stream day 1 | PASS | PASS | PASS | PASS | PASS | FAIL | **PENDING_HUMAN_APPROVAL** |
| Simulated / stream day 30 (drifted) | PASS | PASS | PASS | **FAIL** (score PSI 0.56, max CSI 2.12, ECE 0.083) | PASS | FAIL | **BLOCKED** |
| Simulated / unseen population (no sample) | PASS | PASS | PASS | NOT_VERIFIED | PASS | FAIL | **NOT_VERIFIED** |

- **No bundle is currently deployment-eligible.** The in-distribution scopes await a real named human approval.
- **The external Kaggle population is BLOCKED.** No new independent data exists, so its eligibility cannot be re-established without new data.
- The external results were used only to *assess* eligibility. Nothing was re-tuned on them, and they are not presented as independent validation of any change.

## 4. Registry remediation

The earlier demo run had promoted a champion in each track's local registry, using the placeholder reviewer "repository-owner (demo)". Under policy v2 that approval fails Gate F, so:
- the champion alias was **revoked** (Kaggle v4, simulated v1);
- the version state was set to `approval_revoked`;
- `policy_v2_review` and `champion_revoked` events were appended to the audit trail.

No history was deleted. The previous events (`gate_decision`, `registered`, `approved`, `promoted`, `rolled_back`) remain.

## 5. Approval procedure

1. Run `python -m churn_v2.governance.deployment_review --track <t>`.
2. A named reviewer reads `MODEL_CARD.md`, `MODEL_VALIDATION_REPORT.md` and the review JSON.
3. The reviewer records the approval: `LocalModelRegistry.approve(version, reviewer="<name>", note=...)`. For the MLflow path, use `register_model.py approve --approved-by <name>`.
4. Promote only for scopes marked ELIGIBLE.

The locked test split is not a repeated gate.

## 6. Legacy MLflow path

- `register_challenger` in the DAG never sets `champion`.
- `register_model.py promote` and `ModelRegistry.promote_model` require the `approved_by` tag.
