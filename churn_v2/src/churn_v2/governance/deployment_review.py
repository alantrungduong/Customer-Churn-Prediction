"""Apply the Gate A-F deployment policy to each track's final bundle.

Scopes evaluated:
* ``in_distribution`` - the development population (evidence: validation split)
* external populations with a sample available:
    kaggle    -> Kaggle testing file (already observed; assessment only, no tuning)
    simulated -> simulated stream day 1 and day 30 (simulation-based)

The local registry's champion (set during the earlier demo run with a
placeholder reviewer) is re-evaluated. If Gate F fails, the champion alias is
revoked; all history and audit events are preserved.

Usage: python -m churn_v2.governance.deployment_review --track kaggle
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from churn_v2 import config
from churn_v2.data.splits import load_split
from churn_v2.governance import policy as P
from churn_v2.governance.promotion import LocalModelRegistry
from churn_v2.pipelines.experiments import art_dir, out_dir, save_json
from churn_v2.serving.bundle import ModelBundle

TRACK_POLICY = {
    # simulated: Bayes AUC of the true probability is ~0.68 on validation, so 0.70 would
    # block even the true data-generating model; 0.60 keeps a margin above random.
    "simulated": P.DeploymentPolicy(min_roc_auc=0.60, min_ks=0.15),
    "kaggle": P.DeploymentPolicy(min_roc_auc=0.70, min_ks=0.20),
}


def main(track: str) -> dict:
    pol = TRACK_POLICY[track]
    split = load_split(config.DATA_DIR / track / "dev")
    tr, va = split["train"], split["validation"]
    bpath = art_dir(track) / "final_bundle.joblib"
    bundle = ModelBundle.load(bpath)
    reg = LocalModelRegistry(art_dir(track) / "registry")
    sha_file = art_dir(track) / "final_bundle.sha256"
    if not sha_file.exists():  # register the checksum once; later reviews verify against it
        sha_file.write_text(P.file_sha256(bpath))
    expected_sha = sha_file.read_text().strip()

    y, p = P._validation_scores(bundle, va)
    gate_a = P.gate_a_data_quality(split, bundle, out_dir(track) / "test_access_log.jsonl")
    gate_b = P.gate_b_discrimination(y, p, pol)
    gate_c = P.gate_c_calibration(y, p, pol)
    gate_e = P.gate_e_deployment(bpath, expected_sha, va, pol)
    champ = reg.champion()
    approvals = [e for e in reg.audit.entries() if e["event"] == "approved" and champ and e.get("version") == champ["version"]]
    events = [e["event"] for e in reg.audit.entries()]
    # rollback readiness: a previous champion exists, or this is explicitly the first champion
    rollback_ready = True if champ else None
    gate_f = P.gate_f_human(approvals[-1] if approvals else None, events, rollback_ready)

    scopes = {"in_distribution": (None, False)}
    if track == "kaggle":
        scopes["kaggle_external_population"] = (pd.read_parquet(config.DATA_DIR / "kaggle" / "external_test.parquet"), True)
    else:
        stream = pd.read_parquet(config.DATA_DIR / "simulated" / "monitoring_stream.parquet")
        days = sorted(stream["event_date"].unique())
        scopes["simulated_stream_day_1"] = (stream[stream["event_date"] == days[0]], True)
        scopes["simulated_stream_day_30"] = (stream[stream["event_date"] == days[-1]], True)
    scopes["unseen_population_without_sample"] = (None, True)

    review = {"track": track, "bundle": bundle.metadata.get("model"), "bundle_sha256": expected_sha, "policy": pol.__dict__, "scopes": {}}
    for scope, (target, required) in scopes.items():
        gate_d = P.gate_d_stability(bundle, tr, va, pol, target=target, target_label=scope, target_required=required)
        gates = {g.gate: g for g in (gate_a, gate_b, gate_c, gate_d, gate_e, gate_f)}
        review["scopes"][scope] = {"decision": P.decide(gates), "gates": P.to_dict(gates)}
        print(track, scope, review["scopes"][scope]["decision"], flush=True)

    # Registry: the demo champion was approved by a placeholder reviewer -> Gate F fails.
    if champ and gate_f.status != P.PASS:
        reg.audit.record("policy_v2_review", version=champ["version"], gate_f=gate_f.status,
                         note="Champion approved by a placeholder reviewer in the demo run; not acceptable under policy v2")
        revoked = reg.revoke_champion(reason="Gate F (human approval) not satisfied under deployment policy v2")
        review["registry_action"] = {"revoked_champion_version": revoked, "history_preserved": True}
    else:
        prior = [e for e in reg.audit.entries() if e["event"] == "champion_revoked"]
        review["registry_action"] = {"revoked_champion_version": prior[-1]["version"] if prior else None,
                                     "note": "revocation recorded in an earlier review run" if prior else "no champion"}
    review["registry_audit_events"] = [e["event"] for e in reg.audit.entries()]
    save_json(review, out_dir(track) / "deployment_review.json")
    return review


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["kaggle", "simulated"], required=True)
    main(ap.parse_args().track)
