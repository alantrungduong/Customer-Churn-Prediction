"""Phase 3-13 experimental campaign, organised as independent stages.

Run a stage:  ``python -m churn_v2.pipelines.experiments --track simulated --stage baseline``

Tracks
------
* ``kaggle``    - development = Kaggle training file; external = Kaggle testing file
* ``simulated`` - ground-truth controlled data (p_true known)

Data use per stage (enforced by what each function receives):
* train        : CV, HPO, feature selection, model fitting
* validation   : early stopping, model/feature-set/calibration/threshold selection
* calibration  : fitting the calibrator only
* test         : opened once in ``final`` through TestSetGuard
* external     : evaluated once in ``final`` (kaggle track); never used for choices

Results are written to ``docs/v2/results/<track>/`` and large artifacts to
``churn_v2/artifacts/<track>/``.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from churn_v2 import config
from churn_v2.data.splits import TestSetGuard, load_split
from churn_v2.evaluation.bootstrap import bootstrap_ci, paired_bootstrap_diff
from churn_v2.evaluation.calibration import ProbabilityCalibrator
from churn_v2.evaluation.metrics import decile_table, full_report, reliability_table
from churn_v2.evaluation.segments import fairness_summary, segment_table
from churn_v2.evaluation.threshold import CostModel, select_threshold, threshold_grid
from churn_v2.governance.lineage import lineage_record
from churn_v2.models.registry import MODEL_NAMES, ExperimentSpec
from churn_v2.models.training import cross_validate_spec, fit_final, optimise
from churn_v2.serving.bundle import ModelBundle

warnings.filterwarnings("ignore")

CV_SAMPLE = {"kaggle": 60_000, "simulated": None}  # kaggle train has 264k rows
HPO_BUDGET = {  # (n_trials, timeout seconds, cv folds) per model; fixed before running
    "kaggle": (10, 240, 3),
    "simulated": (25, 420, 3),
}
COST = CostModel(cost_fp=1.0, cost_fn=5.0)
SEED = config.GLOBAL_SEED
N_JOBS = 6


# ------------------------------------------------------------------ helpers
def out_dir(track: str) -> Path:
    d = config.RESULTS_DIR / track
    d.mkdir(parents=True, exist_ok=True)
    return d


def art_dir(track: str) -> Path:
    d = config.ARTIFACT_DIR / track
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def load_json(path: Path):
    return json.loads(path.read_text())


def load_track(track: str):
    split = load_split(config.DATA_DIR / track / "dev")
    ext = pd.read_parquet(config.DATA_DIR / "kaggle" / "external_test.parquet") if track == "kaggle" else None
    return split, ext


def XY(df):
    return df[config.RAW_FEATURES], df[config.TARGET]


def cv_frame(track, train):
    n = CV_SAMPLE[track]
    if n and len(train) > n:
        return train.groupby(config.TARGET, group_keys=False).apply(lambda g: g.sample(int(round(n * len(g) / len(train))), random_state=SEED))
    return train


def evaluate_on(pipe, df) -> dict:
    X, y = XY(df)
    p = pipe.predict_proba(X)[:, 1]
    return full_report(y.to_numpy(), p, 0.5) | {"_p": p}


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def time_inference(pipe, X, n_rep=3) -> float:
    one = X.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(n_rep * 10):
        pipe.predict_proba(one)
    single_ms = (time.perf_counter() - t0) / (n_rep * 10) * 1000
    return single_ms


# ------------------------------------------------------------------ stages
def stage_baseline(track: str):
    """All 7 models, raw features, default params: CV on train + validation scores."""
    split, _ = load_track(track)
    tr, va = split["train"], split["validation"]
    cvf = cv_frame(track, tr)
    rows = []
    for m in MODEL_NAMES:
        spec = ExperimentSpec(m)
        t0 = time.perf_counter()
        cv = cross_validate_spec(spec, *XY(cvf), n_splits=5, seed=SEED, n_jobs=N_JOBS)
        pipe, meta = fit_final(spec, *XY(tr), *XY(va), seed=SEED, n_jobs=N_JOBS)
        ev = evaluate_on(pipe, va)
        size_kb = _size_kb(pipe)
        rows.append(
            {
                "model": m,
                "cv_auc_mean": cv["cv_auc_mean"],
                "cv_auc_std": cv["cv_auc_std"],
                "cv_logloss_mean": cv["cv_logloss_mean"],
                **{f"val_{k}": v for k, v in strip(ev).items() if k in ("roc_auc", "pr_auc", "gini", "ks", "log_loss", "brier", "ece", "accuracy", "f1", "mcc")},
                "fit_time_s": meta["fit_time_s"],
                "best_iteration": meta.get("best_iteration"),
                "latency_single_ms": time_inference(pipe, XY(va)[0]),
                "model_size_kb": size_kb,
                "elapsed_s": time.perf_counter() - t0,
            }
        )
        print(m, round(rows[-1]["cv_auc_mean"], 4), round(rows[-1]["val_roc_auc"], 4), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir(track) / "stage_baseline.csv", index=False)
    return df


def _size_kb(obj) -> float:
    import io

    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.tell() / 1024


def stage_features(track: str):
    """Feature-engineering ablation x feature-selection comparison (CV on train)."""
    split, _ = load_track(track)
    cvf = cv_frame(track, split["train"])
    selectors = ["none", "variance", "correlation", "mutual_info", "rfecv", "l1", "tree"]
    rows = []
    for m in ["logistic_regression", "lightgbm"]:
        for fe in [False, True]:
            for sel in selectors:
                spec = ExperimentSpec(m, engineered=fe, selector=sel)
                t0 = time.perf_counter()
                cv = cross_validate_spec(spec, *XY(cvf), n_splits=5, seed=SEED, n_jobs=N_JOBS, collect_selection=True)
                sets = cv.get("selected_sets")
                raw_union = None
                if sets:
                    raw_union = sorted({_raw_name(n) for s in sets for n in s})
                rows.append(
                    {
                        "model": m,
                        "engineered": fe,
                        "selector": sel,
                        "cv_auc_mean": cv["cv_auc_mean"],
                        "cv_auc_std": cv["cv_auc_std"],
                        "cv_logloss_mean": cv["cv_logloss_mean"],
                        "n_selected_mean": cv.get("n_selected_mean"),
                        "selection_stability_jaccard": cv.get("selection_stability_jaccard"),
                        "raw_features_selected_any_fold": json.dumps(raw_union) if raw_union else None,
                        "elapsed_s": time.perf_counter() - t0,
                    }
                )
                print(m, fe, sel, round(cv["cv_auc_mean"], 4), cv.get("n_selected_mean"), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir(track) / "stage_features.csv", index=False)
    return df


def _raw_name(transformed: str) -> str:
    """Map a transformed column name back to its raw/engineered source feature."""
    name = transformed.split("__", 1)[-1]
    for f in sorted(config.RAW_FEATURES + ["tenure_group", "spend_group"], key=len, reverse=True):
        if name == f or name.startswith(f + "_"):
            return f
    return name


def stage_imbalance(track: str):
    """Imbalance strategies (resampling inside training folds only).

    Run on the natural data and, for the simulated track, on a controlled
    low-prevalence variant (intercept -0.30, ~13% churn) - clearly labelled as
    a controlled experiment, not the natural distribution.
    """
    from churn_v2.data.sources import generate_simulated
    from churn_v2.data.splits import stratified_split

    split, _ = load_track(track)
    variants = {"natural": split}
    if track == "simulated":
        low = generate_simulated(100_000, seed=303, intercept=-0.30)
        variants["controlled_low_prevalence"] = stratified_split(low, seed=SEED, dataset_name="sim_low_prev")
    rows = []
    for vname, sp in variants.items():
        tr, va = cv_frame(track, sp["train"]), sp["validation"]
        for m in ["logistic_regression", "lightgbm"]:
            for imb in ["none", "class_weight", "random_over", "random_under", "smotenc"]:
                spec = ExperimentSpec(m, imbalance=imb)
                pipe, _ = fit_final(spec, *XY(tr), *XY(va) if m == "lightgbm" else (None, None), seed=SEED, n_jobs=N_JOBS)
                X, y = XY(va)
                p = pipe.predict_proba(X)[:, 1]
                thr = select_threshold(y, p, "f1")["threshold"]
                r05 = full_report(y.to_numpy(), p, 0.5)
                rows.append(
                    {
                        "variant": vname,
                        "prevalence_train": float(sp["train"][config.TARGET].mean()),
                        "model": m,
                        "imbalance": imb,
                        "val_roc_auc": r05["roc_auc"],
                        "val_pr_auc": r05["pr_auc"],
                        "val_brier": r05["brier"],
                        "val_mean_predicted": r05["mean_predicted"],
                        "val_prevalence": r05["prevalence"],
                        "recall@0.5": r05["recall"],
                        "precision@0.5": r05["precision"],
                        "f1@0.5": r05["f1"],
                        "balanced_acc@0.5": r05["balanced_accuracy"],
                        "specificity@0.5": r05["specificity"],
                        "f1_opt_threshold": thr,
                        "f1@opt": full_report(y.to_numpy(), p, thr)["f1"],
                    }
                )
                print(vname, m, imb, round(r05["roc_auc"], 4), round(r05["pr_auc"], 4), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir(track) / "stage_imbalance.csv", index=False)
    return df


def stage_hpo(track: str):
    """Optuna TPE per model (budget fixed in HPO_BUDGET) on the training split."""
    split, _ = load_track(track)
    tr, va = split["train"], split["validation"]
    cvf = cv_frame(track, tr)
    n_trials, timeout, folds = HPO_BUDGET[track]
    fe = _chosen_feature_engineering(track)
    rows, best = [], {}
    for m in [x for x in MODEL_NAMES if x != "dummy"]:
        spec = ExperimentSpec(m, engineered=fe)
        res = optimise(spec, *XY(cvf), n_trials=n_trials, timeout_s=timeout, n_splits=folds, seed=SEED, n_jobs=N_JOBS)
        res["trials"].to_csv(out_dir(track) / f"hpo_trials_{m}.csv", index=False)
        default_cv = cross_validate_spec(spec, *XY(cvf), n_splits=folds, seed=SEED, n_jobs=N_JOBS)["cv_auc_mean"]
        tuned = ExperimentSpec(m, res["best_params"], engineered=fe)
        pipe, meta = fit_final(tuned, *XY(tr), *XY(va), seed=SEED, n_jobs=N_JOBS)
        ev = evaluate_on(pipe, va)
        best[m] = res["best_params"]
        rows.append(
            {
                "model": m,
                "engineered": fe,
                "default_cv_auc": default_cv,
                "tuned_cv_auc": res["best_cv_auc"],
                "cv_gain": res["best_cv_auc"] - default_cv,
                "n_trials": res["n_trials_completed"],
                "hpo_elapsed_s": res["elapsed_s"],
                "val_roc_auc": ev["roc_auc"],
                "val_log_loss": ev["log_loss"],
                "val_brier": ev["brier"],
                "val_pr_auc": ev["pr_auc"],
                "best_iteration": meta.get("best_iteration"),
                "best_params": json.dumps(res["best_params"]),
            }
        )
        print(m, round(default_cv, 4), "->", round(res["best_cv_auc"], 4), "val", round(ev["roc_auc"], 4), flush=True)
    pd.DataFrame(rows).to_csv(out_dir(track) / "stage_hpo.csv", index=False)
    save_json({"engineered": fe, "best_params": best, "budget": dict(zip(["n_trials", "timeout_s", "cv_folds"], HPO_BUDGET[track]))}, out_dir(track) / "hpo_best_params.json")


def _chosen_feature_engineering(track: str) -> bool:
    """Engineered features are kept only if they improve CV AUC of LightGBM and
    LR by more than one CV standard deviation (decision from stage_features)."""
    p = out_dir(track) / "stage_features.csv"
    if not p.exists():
        return False
    f = pd.read_csv(p)
    f = f[f["selector"] == "none"]
    gains = []
    for m in f["model"].unique():
        a = f[(f["model"] == m) & (~f["engineered"])].iloc[0]
        b = f[(f["model"] == m) & (f["engineered"])].iloc[0]
        gains.append(b["cv_auc_mean"] - a["cv_auc_mean"] > max(a["cv_auc_std"], 1e-4))
    return all(gains)


def stage_select(track: str):
    """Pick the candidate on VALIDATION ROC-AUC (primary) with paired bootstrap;
    ties (CI includes 0) are broken by validation log loss, then fit time."""
    split, _ = load_track(track)
    tr, va = split["train"], split["validation"]
    hp = load_json(out_dir(track) / "hpo_best_params.json")
    preds, metas, rows = {}, {}, []
    X_va, y_va = XY(va)
    for m in [x for x in MODEL_NAMES if x != "dummy"]:
        spec = ExperimentSpec(m, hp["best_params"].get(m, {}), engineered=hp["engineered"])
        pipe, meta = fit_final(spec, *XY(tr), *XY(va), seed=SEED, n_jobs=N_JOBS)
        p = pipe.predict_proba(X_va)[:, 1]
        preds[m] = p
        metas[m] = (spec, pipe, meta)
        joblib.dump(pipe, art_dir(track) / f"candidate_{m}.joblib")
        rows.append({"model": m, "val_roc_auc": roc_auc_score(y_va, p), "val_log_loss": log_loss(y_va, np.clip(p, 1e-15, 1 - 1e-15)), "fit_time_s": meta["fit_time_s"]})
    tab = pd.DataFrame(rows).sort_values(["val_roc_auc", "val_log_loss"], ascending=[False, True]).reset_index(drop=True)
    leader = tab.loc[0, "model"]
    comps = []
    for m in tab["model"][1:]:
        d = paired_bootstrap_diff(y_va.to_numpy(), preds[m], preds[leader], roc_auc_score, n_boot=300, seed=SEED)
        comps.append({"leader": leader, "other": m, **d})
    comp = pd.DataFrame(comps)
    tied = [leader] + comp.loc[~comp["significant"], "other"].tolist()
    chosen = tab[tab["model"].isin(tied)].sort_values(["val_log_loss", "fit_time_s"]).iloc[0]["model"]
    tab.to_csv(out_dir(track) / "stage_select_validation.csv", index=False)
    comp.to_csv(out_dir(track) / "stage_select_paired_bootstrap.csv", index=False)
    pd.DataFrame(preds | {"y": y_va.to_numpy()}).to_parquet(art_dir(track) / "validation_predictions.parquet")
    save_json({"leader_by_auc": leader, "statistically_tied_with_leader": tied, "chosen": chosen, "rule": "max val AUC; among models not significantly worse (paired bootstrap 95% CI), min val log loss then fit time"}, out_dir(track) / "selection.json")
    print("chosen", chosen, "tied", tied, flush=True)


def stage_calibrate(track: str):
    """Fit sigmoid / isotonic on the CALIBRATION split; compare on VALIDATION."""
    split, _ = load_track(track)
    ca, va = split["calibration"], split["validation"]
    sel = load_json(out_dir(track) / "selection.json")
    rows, curves = [], {}
    models = sorted(set([sel["chosen"], "logistic_regression", "lightgbm", "random_forest"]))
    for m in models:
        pipe = joblib.load(art_dir(track) / f"candidate_{m}.joblib")
        p_ca = pipe.predict_proba(XY(ca)[0])[:, 1]
        p_va = pipe.predict_proba(XY(va)[0])[:, 1]
        for method in ["none", "sigmoid", "isotonic"]:
            cal = ProbabilityCalibrator(method).fit(p_ca, XY(ca)[1])
            q = cal.transform(p_va)
            r = full_report(XY(va)[1].to_numpy(), q)
            row = {"model": m, "method": method, **{k: r[k] for k in ("roc_auc", "log_loss", "brier", "ece", "calibration_intercept", "calibration_slope", "mean_predicted", "prevalence")}}
            if track == "simulated":
                row["mae_vs_p_true"] = float(np.mean(np.abs(q - va["p_true"].to_numpy())))
            rows.append(row)
            curves[f"{m}|{method}"] = reliability_table(XY(va)[1].to_numpy(), q).to_dict(orient="list")
            joblib.dump(cal, art_dir(track) / f"calibrator_{m}_{method}.joblib")
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir(track) / "stage_calibration.csv", index=False)
    save_json(curves, out_dir(track) / "calibration_curves.json")
    c = tab[tab["model"] == sel["chosen"]].sort_values(["log_loss", "ece"])
    best = c.iloc[0]["method"]
    # prefer "none" unless calibration improves validation log loss by > 0.001
    none_ll = float(c[c["method"] == "none"]["log_loss"].iloc[0])
    if none_ll - float(c.iloc[0]["log_loss"]) <= 1e-3:
        best = "none"
    save_json({"model": sel["chosen"], "chosen_method": best, "rule": "min validation log loss; keep 'none' unless improvement > 0.001"}, out_dir(track) / "calibration_choice.json")
    print(tab.round(4).to_string(), "\nchosen", best, flush=True)


def stage_threshold(track: str):
    split, _ = load_track(track)
    va = split["validation"]
    sel = load_json(out_dir(track) / "selection.json")
    cc = load_json(out_dir(track) / "calibration_choice.json")
    pipe = joblib.load(art_dir(track) / f"candidate_{sel['chosen']}.joblib")
    cal = joblib.load(art_dir(track) / f"calibrator_{sel['chosen']}_{cc['chosen_method']}.joblib")
    X, y = XY(va)
    q = cal.transform(pipe.predict_proba(X)[:, 1])
    out = {o: select_threshold(y, q, o, COST) for o in ["fixed_0.5", "f1", "youden", "cost"]}
    grid = threshold_grid(y, q)
    grid["expected_cost"] = (grid["fp"] * COST.cost_fp + grid["fn"] * COST.cost_fn) / len(y)
    grid.to_csv(out_dir(track) / "stage_threshold_grid.csv", index=False)
    out["chosen"] = out["cost"]
    out["cost_model"] = COST.__dict__
    out["note"] = "Operating threshold = expected-cost minimiser on validation under the documented cost assumption (FN = 5 x FP)."
    save_json(out, out_dir(track) / "threshold_choice.json")
    print(json.dumps(out, indent=1), flush=True)


def stage_final(track: str):
    """Build the bundle, then open the locked test (and external set) ONCE."""
    split, ext = load_track(track)
    sel = load_json(out_dir(track) / "selection.json")
    cc = load_json(out_dir(track) / "calibration_choice.json")
    th = load_json(out_dir(track) / "threshold_choice.json")
    hp = load_json(out_dir(track) / "hpo_best_params.json")
    pipe = joblib.load(art_dir(track) / f"candidate_{sel['chosen']}.joblib")
    cal = joblib.load(art_dir(track) / f"calibrator_{sel['chosen']}_{cc['chosen_method']}.joblib")
    thr = th["chosen"]["threshold"]
    bundle = ModelBundle(
        pipe, cal, thr,
        metadata={
            "track": track, "model": sel["chosen"], "params": hp["best_params"].get(sel["chosen"], {}),
            "engineered_features": hp["engineered"], "calibration": cc["chosen_method"], "threshold_rule": th["note"],
            "split_manifest": split.manifest, "lineage": lineage_record(),
        },
    )
    bundle.save(art_dir(track) / "final_bundle.joblib")

    guard = TestSetGuard(split["test"], out_dir(track) / "test_access_log.jsonl")
    te = guard.open("final_evaluation")
    sets = {"validation": split["validation"], "test": te}
    if ext is not None:
        sets["external"] = ext
    results, preds = {}, {}
    for name, df in sets.items():
        out = bundle.predict_frame(df)
        y = df[config.TARGET].to_numpy()
        q = out["probability_churn"].to_numpy()
        rep = full_report(y, q, thr)
        rep05 = full_report(y, q, 0.5)
        ci = {
            "roc_auc": bootstrap_ci(y, q, roc_auc_score, n_boot=500, seed=SEED),
            "brier": bootstrap_ci(y, q, lambda a, b: float(np.mean((b - a) ** 2)), n_boot=500, seed=SEED),
        }
        results[name] = {"at_operating_threshold": rep, "at_0.5": rep05, "bootstrap_ci": ci}
        if track == "simulated":
            results[name]["mae_vs_p_true"] = float(np.mean(np.abs(q - df["p_true"].to_numpy())))
            results[name]["bayes_reference"] = full_report(y, df["p_true"].to_numpy(), thr)
        decile_table(y, q).to_csv(out_dir(track) / f"final_deciles_{name}.csv", index=False)
        preds[name] = pd.DataFrame({config.ID_COL: df[config.ID_COL].to_numpy(), "y": y, "p": q, "p_raw": out["probability_churn_raw"].to_numpy()})
        preds[name].to_parquet(art_dir(track) / f"final_predictions_{name}.parquet", index=False)
    # dummy baseline on test for reference
    results["test"]["dummy_prior_auc"] = 0.5
    seg = segment_table(te.assign(_p=preds["test"]["p"].to_numpy()), config.TARGET, "_p", thr)
    seg.to_csv(out_dir(track) / "final_segments_test.csv", index=False)
    fair = [fairness_summary(seg, s) for s in ["age", "gender", "contract", "subscription", "tenure", "spend"]]
    save_json(fair, out_dir(track) / "final_fairness_test.json")
    if ext is not None:
        seg_e = segment_table(ext.assign(_p=preds["external"]["p"].to_numpy()), config.TARGET, "_p", thr)
        seg_e.to_csv(out_dir(track) / "final_segments_external.csv", index=False)
    results["test_access_count"] = len(guard.accesses)
    results["bundle"] = {"model": sel["chosen"], "calibration": cc["chosen_method"], "threshold": thr}
    save_json(results, out_dir(track) / "final_results.json")
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v["at_operating_threshold"].items() if kk in ("roc_auc", "pr_auc", "ks", "brier", "ece", "f1", "recall", "precision")} for k, v in results.items() if isinstance(v, dict) and "at_operating_threshold" in v}, indent=1), flush=True)


STAGES = {
    "baseline": stage_baseline,
    "features": stage_features,
    "imbalance": stage_imbalance,
    "hpo": stage_hpo,
    "select": stage_select,
    "calibrate": stage_calibrate,
    "threshold": stage_threshold,
    "final": stage_final,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["kaggle", "simulated"], required=True)
    ap.add_argument("--stage", choices=list(STAGES) + ["all"], required=True)
    a = ap.parse_args()
    stages = list(STAGES) if a.stage == "all" else [a.stage]
    for s in stages:
        t0 = time.perf_counter()
        print(f"=== {a.track}:{s}", flush=True)
        STAGES[s](a.track)
        print(f"=== {a.track}:{s} done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
