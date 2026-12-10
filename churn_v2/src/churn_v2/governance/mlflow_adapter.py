"""Log V2 experiments to MLflow with full lineage, and run the promotion gate.

Uses a local file-based tracking store by default (``churn_v2/mlruns``), so it
runs without a tracking server. Set ``MLFLOW_TRACKING_URI`` to use a server.

Usage: ``python -m churn_v2.governance.mlflow_adapter --track simulated``
"""
from __future__ import annotations

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

from churn_v2 import config
from churn_v2.data.splits import load_split
from churn_v2.evaluation.metrics import full_report
from churn_v2.governance.lineage import lineage_record
from churn_v2.governance.promotion import GatePolicy, LocalModelRegistry, evaluate_gate
from churn_v2.monitoring.psi import StabilityMonitor
from churn_v2.pipelines.experiments import XY, art_dir, load_json, out_dir, save_json

TRACK_POLICY = {
    # simulated track: Bayes-optimal AUC is ~0.67, so a 0.70 floor would reject the true model
    "simulated": GatePolicy(min_roc_auc=0.60, max_ece=0.05),
    "kaggle": GatePolicy(min_roc_auc=0.70, max_ece=0.05),
}


def main(track: str):
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", (config.PROJECT_ROOT / "mlruns").as_uri())
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(f"churn_v2_{track}")
    split = load_split(config.DATA_DIR / track / "dev")
    tr, va, ca = split["train"], split["validation"], split["calibration"]
    sel = load_json(out_dir(track) / "selection.json")
    cc = load_json(out_dir(track) / "calibration_choice.json")
    hp = load_json(out_dir(track) / "hpo_best_params.json")
    lineage = lineage_record()
    policy = TRACK_POLICY[track]
    reg = LocalModelRegistry(art_dir(track) / "registry")
    decisions = []
    from churn_v2.data.validation import validate_frame

    dq_passed = bool(validate_frame(tr).passed and validate_frame(va).passed)
    ref_score_all = {}
    for m in ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "catboost"]:
        pipe = joblib.load(art_dir(track) / f"candidate_{m}.joblib")
        method = cc["chosen_method"] if m == sel["chosen"] else "none"
        cal_path = art_dir(track) / f"calibrator_{m}_{method}.joblib"
        if cal_path.exists():
            cal = joblib.load(cal_path)
        else:
            from churn_v2.evaluation.calibration import ProbabilityCalibrator

            cal = ProbabilityCalibrator("none").fit(np.zeros(2), np.array([0, 1]))
        p_va = cal.transform(pipe.predict_proba(XY(va)[0])[:, 1])
        p_tr = cal.transform(pipe.predict_proba(XY(tr)[0])[:, 1])
        metrics = full_report(XY(va)[1].to_numpy(), p_va, 0.5)
        mon = StabilityMonitor([]).fit(tr, p_tr)
        score_psi = float(mon.report(va, p_va).query("index == 'PSI (score)'")["value"].iloc[0])
        champ = reg.champion()
        champ_metrics = {"roc_auc": champ["metadata"]["val_auc"]} if champ else None
        decision = evaluate_gate(f"{track}:{m}", metrics, policy, data_validation_passed=dq_passed, score_psi=score_psi, champion_metrics=champ_metrics)
        with mlflow.start_run(run_name=f"{m}") as run:
            mlflow.set_tags({
                "track": track, "model_family": m, "git_commit": lineage["git"]["commit"], "git_dirty": str(lineage["git"]["dirty"]),
                "dataset": split.manifest["dataset"], "dataset_sha256": str(split.manifest.get("dataset_sha256")),
                "train_split_sha256": split.manifest["splits"]["train"]["content_sha256"],
                "validation_split_sha256": split.manifest["splits"]["validation"]["content_sha256"],
                "seed": str(split.manifest["seed"]), "calibration": method, "gate_state": decision.state,
                "selected_candidate": str(m == sel["chosen"]),
                "limitations": "see docs/v2/MODEL_LIMITATIONS.md",
            })
            params = {f"hp_{k}": v for k, v in hp["best_params"].get(m, {}).items()}
            params.update({"engineered_features": hp["engineered"], "feature_set": ",".join(config.RAW_FEATURES)})
            mlflow.log_params(params)
            mlflow.log_metrics({f"val_{k}": float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and np.isfinite(v)})
            mlflow.log_metric("val_score_psi_vs_train", score_psi)
            mlflow.log_dict(split.manifest, "lineage/split_manifest.json")
            mlflow.log_dict(lineage, "lineage/environment.json")
            mlflow.log_dict(decision.to_dict(), "governance/gate_decision.json")
            mlflow.log_artifact(str(art_dir(track) / f"candidate_{m}.joblib"), "model")
            run_id = run.info.run_id
        version = reg.register(f"{track}:{m}", f"runs:/{run_id}/model", {"run_id": run_id, "val_auc": metrics["roc_auc"]}, decision)
        decisions.append({"model": m, "run_id": run_id, "state": decision.state, "registry_version": version, "checks": decision.checks})
        print(m, decision.state, version, flush=True)
    # demonstrate the human approval -> promotion -> rollback path on the selected model
    chosen_version = next(d["registry_version"] for d in decisions if d["model"] == sel["chosen"])
    demo = {}
    if chosen_version:
        reg.approve(chosen_version, reviewer="repository-owner (demo)", note="approved after reviewing MODEL_VALIDATION_REPORT")
        reg.promote(chosen_version)
        other = next((d["registry_version"] for d in decisions if d["registry_version"] and d["registry_version"] != chosen_version), None)
        if other:
            reg.approve(other, reviewer="repository-owner (demo)", note="rollback drill")
            reg.promote(other)
            demo["rolled_back_to"] = reg.rollback()
        demo["final_champion"] = reg.champion()["version"]
    uri_public = uri if os.environ.get("MLFLOW_TRACKING_URI") else "local file store: churn_v2/mlruns"  # no absolute local paths in results
    save_json({"tracking_uri": uri_public, "policy": policy.__dict__, "decisions": decisions, "approval_demo": demo, "audit_events": [e["event"] for e in reg.audit.entries()]}, out_dir(track) / "governance_run.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["kaggle", "simulated"], required=True)
    main(ap.parse_args().track)
