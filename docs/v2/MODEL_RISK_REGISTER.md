# Model Risk Register

Scale: Likelihood (L) and Impact (I) rated 1–3. "Residual" is the risk after the listed controls.

| ID | Risk | L | I | Controls in place | Evidence | Residual |
|---|---|---|---|---|---|---|
| R1 | **Unrepresentative data.** The Kaggle training file is rule-labelled and synthetic, so in-distribution metrics overstate real performance | 3 | 3 | Two-track evaluation; external shifted test; claims limited to methodology | `DATASET_CARD.md`, `TDL-003` | High (inherent; cannot be fixed without real data) |
| R2 | Data leakage between splits / through preprocessing | 2 | 3 | Manifest-verified disjoint splits; fold-safe pipelines; TestSetGuard; unit tests | `tests/unit/test_data.py`, `test_features_and_leakage.py` | Low |
| R3 | Test-set overfitting via repeated evaluation | 2 | 2 | Single guarded access; access log; protocol fixed in advance | `results/*/test_access_log.jsonl` | Low |
| R4 | Miscalibrated probabilities used as risk estimates | 2 | 2 | Calibration on an independent split; ECE in the gate; calibration monitored under drift | `MODEL_CALIBRATION_REPORT.md` | Medium under distribution shift (external results) |
| R5 | Distribution shift degrades ranking/calibration after deployment | 3 | 2 | PSI/CSI monitoring with configurable thresholds; challenger retraining; no auto-promotion | `MODEL_STABILITY_REPORT.md`, `DRIFT_MONITORING_REPORT.md` | Medium |
| R6 | Concept drift undetected (no labels in production) | 3 | 2 | Explicitly not claimed; performance monitoring only when delayed labels are available | `monitoring/drift.py` docstring | Medium |
| R7 | Unfair outcomes across groups (gender, age) | 2 | 2 | Segment metrics with CIs and minimum sample size; DPD/EOD reported; no compliance claim | `MODEL_FAIRNESS_REPORT.md` | Medium (diagnostic only) |
| R8 | Silent inference failure (legacy batch returned 0) | 2 | 3 | `InferenceInputError`; record-level errors in the API; strict mode in stress tests | `serving/bundle.py`, serving tests | Low |
| R9 | Unapproved model reaches production | 2 | 3 | Blocking gate, approval state, audit trail, rollback | `governance/promotion.py` | Low (local registry tested; MLflow path not executed against a live server) |
| R10 | Non-reproducible results | 2 | 2 | Seeds, checksums, manifests, pinned versions, lineage in the bundle | `REPRODUCIBILITY_GUIDE.md` | Low |
| R11 | Misuse outside intended scope (e.g. credit decisions on people) | 1 | 3 | Model card out-of-scope section; dataset card disclaimer | `MODEL_CARD.md` | Low |
| R12 | Security: path traversal in the drift endpoint; secrets in repo | 2 | 2 | Endpoint hardened; dev-only default credentials documented; no new secrets | serving report, `RELEASE_READINESS_CHECKLIST.md` | Medium (legacy dev credentials in K8s manifests remain) |
| R14 | **Selection mistaken for deployment eligibility.** All 6 Kaggle candidates passed the in-distribution gate, yet the selected model failed on a shifted population | 3 | 3 | Policy v2 separates selection (Gates B/C) from scope-specific deployment eligibility (Gates A–F); target-population PSI/CSI and labelled checks; NOT_VERIFIED when there is no evidence | `policy.py`, `deployment_review.json`, `test_deployment_policy.py` | Low for scopes with evidence; unresolved for populations without samples |
| R15 | Placeholder approvals treated as real (demo champion) | 2 | 3 | Gate F rejects placeholder reviewers; demo champions revoked with history preserved | `MODEL_APPROVAL_POLICY.md` §4 | Low |
| R16 | Pre-existing dependency vulnerabilities in the serving image (GitHub code scanning: 56 critical / 377 high, identical on `main` and the PR) | 3 | 2 | Disclosed; not introduced by V2; separate upgrade PR recommended (mlflow / feast must stay aligned with the Airflow and MLflow images) | PR #16 Trivy check | High until upgraded |
| R13 | Infrastructure behaviour unverified (Docker stack not run) | 3 | 2 | Configuration reviewed; unit/integration tests offline | `KNOWN_LIMITATIONS.md` | Medium |
