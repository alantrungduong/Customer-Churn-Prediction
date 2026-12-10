"""Post-model analyses: explainability, stability, stress tests, simulation-based
temporal validation and report figures. Requires ``experiments --stage final``.

Usage: ``python -m churn_v2.pipelines.post_model --track simulated --stage explain``
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from churn_v2 import config
from churn_v2.data.splits import TestSetGuard, load_split
from churn_v2.evaluation.metrics import full_report
from churn_v2.models.registry import ExperimentSpec
from churn_v2.models.training import fit_final
from churn_v2.monitoring.drift import drift_report
from churn_v2.monitoring.psi import StabilityMonitor
from churn_v2.monitoring.stress import prevalence_resample, scenarios
from churn_v2.pipelines.experiments import XY, art_dir, load_json, out_dir, save_json
from churn_v2.serving.bundle import InferenceInputError, ModelBundle

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 9})
FIG = config.FIGURES_DIR


def _bundle(track) -> ModelBundle:
    return ModelBundle.load(art_dir(track) / "final_bundle.joblib")


# ------------------------------------------------------------------ explain
def stage_explain(track: str):
    import shap

    split = load_split(config.DATA_DIR / track / "dev")
    va = split["validation"]
    b = _bundle(track)
    pipe = b.pipeline
    model = pipe.named_steps["model"]
    pre = pipe[:-1]
    sample = va.sample(min(3000, len(va)), random_state=0)
    Xs = pre.transform(sample[config.RAW_FEATURES])
    names = list(Xs.columns)
    res: dict = {"model": b.metadata.get("model")}

    # permutation importance on RAW features (whole pipeline, validation rows)
    pi = permutation_importance(pipe, sample[config.RAW_FEATURES], sample[config.TARGET], scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=1)
    pim = pd.DataFrame({"feature": config.RAW_FEATURES, "auc_drop_mean": pi.importances_mean, "auc_drop_std": pi.importances_std}).sort_values("auc_drop_mean", ascending=False)
    pim.to_csv(out_dir(track) / "explain_permutation_importance.csv", index=False)

    # SHAP on the transformed feature space
    if hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, Xs)
        sv = explainer(Xs)
        coefs = pd.DataFrame({"feature": names, "coefficient_logodds_per_sd": model.coef_[0], "odds_ratio_per_sd": np.exp(model.coef_[0])}).sort_values("coefficient_logodds_per_sd", key=np.abs, ascending=False)
        coefs.to_csv(out_dir(track) / "explain_lr_coefficients.csv", index=False)
        res["intercept"] = float(model.intercept_[0])
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer(Xs)
        if sv.values.ndim == 3:  # some versions return per-class
            sv = sv[..., 1]
        if hasattr(model, "feature_importances_"):
            pd.DataFrame({"feature": names, "importance": model.feature_importances_}).sort_values("importance", ascending=False).to_csv(out_dir(track) / "explain_tree_importance.csv", index=False)
    mean_abs = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv.values).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    mean_abs.to_csv(out_dir(track) / "explain_shap_global.csv", index=False)
    res["shap_explainer"] = type(explainer).__name__
    res["shap_n_rows"] = int(len(sample))
    res["top_shap_features"] = mean_abs.head(8).to_dict(orient="records")
    res["top_permutation_features"] = pim.head(8).to_dict(orient="records")

    plt.figure()
    shap.summary_plot(sv, Xs, show=False, max_display=15)
    plt.title(f"SHAP summary ({track}, {res['model']}) - log-odds scale")
    plt.savefig(FIG / f"shap_summary_{track}.png")
    plt.close("all")
    # local explanation: highest-risk validation row
    i = int(np.argmax(b.predict_frame(sample)["probability_churn"].to_numpy()))
    plt.figure()
    shap.plots.waterfall(sv[i], max_display=12, show=False)
    plt.title(f"SHAP waterfall - highest-risk validation customer ({track})")
    plt.savefig(FIG / f"shap_waterfall_{track}.png")
    plt.close("all")
    res["local_example"] = {"row_customer_id": str(sample.iloc[i][config.ID_COL]), "features": sample.iloc[i][config.RAW_FEATURES].to_dict(), "probability_churn": float(b.predict_frame(sample.iloc[[i]])["probability_churn"].iloc[0])}

    # PDP + ICE for top numeric raw features (whole pipeline)
    top_num = [f for f in pim["feature"] if f in config.NUMERIC_FEATURES][:3]
    fig, axes = plt.subplots(1, len(top_num), figsize=(4.2 * len(top_num), 3.4))
    pdp_out = {}
    for ax, f in zip(np.atleast_1d(axes), top_num):
        pdres = partial_dependence(pipe, sample[config.RAW_FEATURES].head(400), [f], kind="both", grid_resolution=20)
        grid = pdres["grid_values"][0]
        for line in pdres["individual"][0][:60]:
            ax.plot(grid, line, color="grey", alpha=0.15, lw=0.6)
        ax.plot(grid, pdres["average"][0], color="#C44E52", lw=2, label="PDP")
        ax.set_title(f"PDP/ICE: {f}")
        ax.set_ylabel("P(churn) (uncalibrated)")
        pdp_out[f] = {"grid": grid.tolist(), "average": pdres["average"][0].tolist()}
    np.atleast_1d(axes)[0].legend()
    fig.savefig(FIG / f"pdp_ice_{track}.png")
    plt.close(fig)
    res["pdp"] = pdp_out
    save_json(res, out_dir(track) / "explain_summary.json")
    print(mean_abs.head(10).round(4).to_string(), "\n", pim.round(4).to_string(), flush=True)


# ------------------------------------------------------------------ stability & drift
def stage_stability(track: str):
    split = load_split(config.DATA_DIR / track / "dev")
    b = _bundle(track)
    tr = split["train"]
    ref_score = b.predict_frame(tr)["probability_churn"].to_numpy()
    out = {}
    guard = TestSetGuard(split["test"], out_dir(track) / "test_access_log.jsonl")
    comparisons = {"validation": split["validation"], "test": guard.open("descriptive_stability")}
    if track == "kaggle":
        comparisons["external"] = pd.read_parquet(config.DATA_DIR / "kaggle" / "external_test.parquet")
    rows = []
    for name, df in comparisons.items():
        cur_score = b.predict_frame(df)["probability_churn"].to_numpy()
        rep = drift_report(tr, df, ref_score, cur_score, tr[config.TARGET].to_numpy(), df[config.TARGET].to_numpy())
        f = rep["features"].assign(comparison=name)
        rows.append(f)
        out[name] = {k: v for k, v in rep.items() if k != "features"}
    pd.concat(rows).to_csv(out_dir(track) / "stability_feature_drift.csv", index=False)
    mon = StabilityMonitor(config.RAW_FEATURES).fit(tr, ref_score)
    save_json(mon.to_dict(), art_dir(track) / "reference_bins.json")
    tr[config.RAW_FEATURES].sample(min(20000, len(tr)), random_state=0).assign(probability_churn=None).to_parquet(art_dir(track) / "reference_sample.parquet", index=False)

    if track == "simulated":
        stream = pd.read_parquet(config.DATA_DIR / "simulated" / "monitoring_stream.parquet")
        daily = []
        for day, g in stream.groupby("event_date"):
            sc = b.predict_frame(g)["probability_churn"].to_numpy()
            rep = drift_report(tr, g, ref_score, sc, tr[config.TARGET].to_numpy(), g[config.TARGET].to_numpy())
            fd = rep["features"].set_index("feature")
            daily.append({
                "date": str(day.date()), "n": len(g), "status": rep["status"], "score_psi": rep["score_psi"],
                "csi_support_calls": fd.loc["support_calls", "csi"], "csi_payment_delay": fd.loc["payment_delay_days", "csi"],
                "csi_age": fd.loc["age", "csi"], "auc": rep["performance_current"]["roc_auc"], "ece": rep["performance_current"]["ece"],
                "prevalence": float(g[config.TARGET].mean()), "mean_predicted": float(sc.mean()),
            })
        dd = pd.DataFrame(daily)
        dd.to_csv(out_dir(track) / "monitoring_stream_daily.csv", index=False)
        out["stream_first_alert_date"] = dd.loc[dd["status"] == "alert", "date"].min() if (dd["status"] == "alert").any() else None
        out["stream_first_warning_date"] = dd.loc[dd["status"] != "ok", "date"].min() if (dd["status"] != "ok").any() else None
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
        x = range(len(dd))
        ax[0].plot(x, dd["score_psi"], label="score PSI")
        ax[0].plot(x, dd["csi_support_calls"], label="CSI support_calls")
        ax[0].plot(x, dd["csi_payment_delay"], label="CSI payment_delay")
        ax[0].plot(x, dd["csi_age"], label="CSI age (no drift injected)")
        ax[0].axhline(0.1, ls="--", c="grey", lw=0.8)
        ax[0].axhline(0.25, ls="--", c="red", lw=0.8)
        ax[0].set_xlabel("simulated day")
        ax[0].legend(fontsize=7)
        ax[0].set_title("Simulated stream: stability indices")
        ax[1].plot(x, dd["prevalence"], label="observed churn rate")
        ax[1].plot(x, dd["mean_predicted"], label="mean predicted P(churn)")
        ax[1].plot(x, dd["ece"], label="ECE")
        ax[1].set_xlabel("simulated day")
        ax[1].legend(fontsize=7)
        ax[1].set_title("Calibration under drift (labels available in simulation)")
        fig.savefig(FIG / "monitoring_stream_simulated.png")
        plt.close(fig)
    save_json(out, out_dir(track) / "stability_summary.json")
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("status", "score_psi", "n_features_major", "auc_drop")}) for k, v in out.items()}, indent=1, default=str), flush=True)


# ------------------------------------------------------------------ stress
def stage_stress(track: str):
    split = load_split(config.DATA_DIR / track / "dev")
    va = split["validation"]
    b = _bundle(track)
    base = b.predict_frame(va)["probability_churn"].to_numpy()
    mon = StabilityMonitor([]).fit(va, base)
    rows = []
    for name, fn in scenarios(seed=0).items():
        df = fn(va)
        row = {"scenario": name, "n": len(df)}
        try:
            out = b.predict_frame(df)  # strict mode: missing values must fail loudly
            row["strict_mode"] = "scored"
        except InferenceInputError as e:
            row["strict_mode"] = f"rejected: {e}"
            out = b.predict_frame(df, allow_missing=True)
        q = out["probability_churn"].to_numpy()
        r = full_report(df[config.TARGET].to_numpy(), q, b.threshold)
        row.update({"roc_auc": r["roc_auc"], "brier": r["brier"], "ece": r["ece"], "recall": r["recall"], "precision": r["precision"], "mean_predicted": r["mean_predicted"], "prevalence": r["prevalence"], "score_psi_vs_baseline": mon.report(df, q).query("index == 'PSI (score)'")["value"].iloc[0]})
        rows.append(row)
    for prev in [0.2, 0.4, 0.7]:
        df = prevalence_resample(va, prev, seed=0)
        q = b.predict_frame(df)["probability_churn"].to_numpy()
        r = full_report(df[config.TARGET].to_numpy(), q, b.threshold)
        rows.append({"scenario": f"prevalence_shift_to_{prev}", "n": len(df), "strict_mode": "scored", "roc_auc": r["roc_auc"], "brier": r["brier"], "ece": r["ece"], "recall": r["recall"], "precision": r["precision"], "mean_predicted": r["mean_predicted"], "prevalence": r["prevalence"], "score_psi_vs_baseline": mon.report(df, q).query("index == 'PSI (score)'")["value"].iloc[0]})
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir(track) / "stress_tests.csv", index=False)
    print(tab.round(4).to_string(), flush=True)


# ------------------------------------------------------------------ temporal (simulation-based)
def stage_temporal(track: str):
    """Simulation-based rolling and expanding-window backtest on the 30-day
    simulated stream. NOT historical real-world backtesting."""
    if track != "simulated":
        save_json({"status": "NOT_APPLICABLE", "reason": "Kaggle files are cross-sectional snapshots without observation/outcome timestamps; temporal validation would require fabricated time."}, out_dir(track) / "temporal_validation.json")
        return
    stream = pd.read_parquet(config.DATA_DIR / "simulated" / "monitoring_stream.parquet").sort_values("event_date")
    days = sorted(stream["event_date"].unique())
    spec = ExperimentSpec("logistic_regression")
    rows = []
    frozen, _ = fit_final(spec, *XY(stream[stream["event_date"].isin(days[:7])]))
    for k in range(7, len(days)):
        test = stream[stream["event_date"] == days[k]]
        Xt, yt = XY(test)
        roll, _ = fit_final(spec, *XY(stream[stream["event_date"].isin(days[k - 7:k])]))
        expd, _ = fit_final(spec, *XY(stream[stream["event_date"].isin(days[:k])]))
        for name, m in [("frozen_first_7_days", frozen), ("rolling_7_day", roll), ("expanding", expd)]:
            p = m.predict_proba(Xt)[:, 1]
            r = full_report(yt.to_numpy(), p, 0.5)
            rows.append({"test_day": str(pd.Timestamp(days[k]).date()), "day_index": k, "strategy": name, "roc_auc": r["roc_auc"], "brier": r["brier"], "ece": r["ece"], "mean_predicted": r["mean_predicted"], "prevalence": r["prevalence"], "bayes_auc": roc_auc_score(yt, test["p_true"])})
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir(track) / "temporal_backtest.csv", index=False)
    summ = tab.groupby("strategy")[["roc_auc", "brier", "ece"]].mean()
    last = tab[tab["day_index"] >= len(days) - 5].groupby("strategy")[["roc_auc", "brier", "ece"]].mean()
    save_json({"status": "SIMULATION_BASED", "mean_over_days": summ.to_dict(), "mean_last_5_days": last.to_dict()}, out_dir(track) / "temporal_validation.json")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for s, g in tab.groupby("strategy"):
        ax[0].plot(g["day_index"], g["ece"], label=s)
        ax[1].plot(g["day_index"], g["brier"], label=s)
    ax[0].set_title("ECE by test day (simulated drift)")
    ax[1].set_title("Brier by test day")
    ax[0].legend(fontsize=7)
    fig.savefig(FIG / "temporal_backtest_simulated.png")
    plt.close(fig)
    print(summ.round(4).to_string(), "\n", last.round(4).to_string(), flush=True)


# ------------------------------------------------------------------ figures
def stage_figures(track: str):
    vp = pd.read_parquet(art_dir(track) / "validation_predictions.parquet")
    y = vp.pop("y").to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m in vp.columns:
        fpr, tpr, _ = roc_curve(y, vp[m])
        ax[0].plot(fpr, tpr, label=f"{m} ({roc_auc_score(y, vp[m]):.3f})")
        pr, rc, _ = precision_recall_curve(y, vp[m])
        ax[1].plot(rc, pr, label=f"{m} ({average_precision_score(y, vp[m]):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[0].set_title(f"ROC - validation ({track})")
    ax[1].set_title(f"Precision-Recall - validation ({track})")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    fig.savefig(FIG / f"roc_pr_validation_{track}.png")
    plt.close(fig)
    curves = load_json(out_dir(track) / "calibration_curves.json")
    sel = load_json(out_dir(track) / "selection.json")["chosen"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for key, c in curves.items():
        m, meth = key.split("|")
        if m == sel:
            ax.plot(c["mean_predicted"], c["observed_rate"], marker="o", label=meth)
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax.set_xlabel("mean predicted P(churn)")
    ax.set_ylabel("observed churn rate")
    ax.set_title(f"Reliability diagram - {sel} ({track}, validation)")
    ax.legend()
    fig.savefig(FIG / f"calibration_reliability_{track}.png")
    plt.close(fig)
    fr = load_json(out_dir(track) / "final_results.json")
    if "external" in fr:
        ext = pd.read_parquet(art_dir(track) / "final_predictions_external.parquet")
        te = pd.read_parquet(art_dir(track) / "final_predictions_test.parquet")
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for name, d in [("internal test", te), ("external (Kaggle testing file)", ext)]:
            from churn_v2.evaluation.metrics import reliability_table

            r = reliability_table(d["y"].to_numpy(), d["p"].to_numpy())
            ax.plot(r["mean_predicted"], r["observed_rate"], marker="o", label=name)
        ax.plot([0, 1], [0, 1], "k--", lw=0.7)
        ax.set_title("Calibration: internal vs external (shifted) data")
        ax.legend(fontsize=7)
        fig.savefig(FIG / "calibration_internal_vs_external_kaggle.png")
        plt.close(fig)
    print("figures written", flush=True)


STAGES = {"explain": stage_explain, "stability": stage_stability, "stress": stage_stress, "temporal": stage_temporal, "figures": stage_figures}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["kaggle", "simulated"], required=True)
    ap.add_argument("--stage", choices=list(STAGES) + ["all"], required=True)
    a = ap.parse_args()
    for s in (list(STAGES) if a.stage == "all" else [a.stage]):
        t0 = time.perf_counter()
        print(f"=== {a.track}:{s}", flush=True)
        STAGES[s](a.track)
        print(f"=== {a.track}:{s} done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
