"""Phase 2: advanced EDA + statistical analysis on TRAINING splits only.

The Kaggle external test file is used only for a descriptive partition
comparison of feature distributions (no label-driven decisions are taken from
it). Outputs: figures in docs/v2/figures, tables in docs/v2/results/eda/.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from churn_v2 import config
from churn_v2.analysis import statistics as st
from churn_v2.data.splits import load_split

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 9})


def _figs_numeric(df, name):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, c in zip(axes.ravel(), config.NUMERIC_FEATURES):
        for lab, color in [(0, "#4C72B0"), (1, "#DD8452")]:
            ax.hist(df.loc[df[config.TARGET] == lab, c], bins=30, alpha=0.55, density=True, color=color, label=f"churn={lab}")
        ax.set_title(c)
    axes.ravel()[-1].axis("off")
    axes.ravel()[0].legend()
    fig.suptitle(f"Numeric distributions by churn - {name} (training split)")
    fig.savefig(config.FIGURES_DIR / f"eda_numeric_{name}.png")
    plt.close(fig)


def _fig_corr(df, name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cols = config.NUMERIC_FEATURES + [config.TARGET]
    for ax, method in zip(axes, ["pearson", "spearman"]):
        c = df[cols].corr(method=method)
        im = ax.imshow(c, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
        ax.set_yticks(range(len(cols)), cols)
        for i in range(len(cols)):
            for j in range(len(cols)):
                ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
        ax.set_title(f"{method.title()} correlation - {name}")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(config.FIGURES_DIR / f"eda_correlation_{name}.png")
    plt.close(fig)


def _fig_rates(tab, name):
    feats = tab["feature"].unique()
    fig, axes = plt.subplots(1, len(feats), figsize=(4 * len(feats), 3.6))
    for ax, f in zip(np.atleast_1d(axes), feats):
        t = tab[tab["feature"] == f]
        ax.errorbar(range(len(t)), t["churn_rate"], yerr=[(t["churn_rate"] - t["ci_low"]).clip(lower=0), (t["ci_high"] - t["churn_rate"]).clip(lower=0)], fmt="o", capsize=3)
        ax.set_xticks(range(len(t)), t["level"], rotation=45, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title(f)
    np.atleast_1d(axes)[0].set_ylabel("churn rate (95% Wilson CI)")
    fig.suptitle(f"Churn rate by segment - {name}")
    fig.savefig(config.FIGURES_DIR / f"eda_churn_rates_{name}.png")
    plt.close(fig)


def analyse(df: pd.DataFrame, name: str, out_dir) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    tables = {
        "describe_numeric": st.describe_numeric(df),
        "describe_categorical": st.describe_categorical(df),
        "numeric_tests": st.numeric_target_tests(df),
        "categorical_tests": st.categorical_target_tests(df),
        "categorical_association": st.categorical_association_matrix(df),
        "mutual_information": st.mutual_information(df),
        "pearson": df[config.NUMERIC_FEATURES + [config.TARGET]].corr("pearson"),
        "spearman": df[config.NUMERIC_FEATURES + [config.TARGET]].corr("spearman"),
        "rule_purity": st.rule_purity(df),
    }
    rates = pd.concat(
        [st.churn_rate_by(df, c) for c in config.CATEGORICAL_FEATURES]
        + [st.churn_rate_by(df, "support_calls", [-1, 2, 5, 7, 10]), st.churn_rate_by(df, "payment_delay_days", [-1, 10, 20, 25, 30]), st.churn_rate_by(df, "age", [17, 30, 45, 60, 100])]
    )
    tables["churn_rates"] = rates
    for k, t in tables.items():
        t.to_csv(out_dir / f"{name}__{k}.csv")
    _figs_numeric(df, name)
    _fig_corr(df, name)
    _fig_rates(rates, name)
    res["n_rows"] = int(len(df))
    res["missing_cells"] = int(df[config.RAW_FEATURES].isna().sum().sum())
    res["prevalence"] = float(df[config.TARGET].mean())
    return res


def main():
    config.ensure_dirs()
    out_dir = config.RESULTS_DIR / "eda"
    k = load_split(config.DATA_DIR / "kaggle" / "dev")
    s = load_split(config.DATA_DIR / "simulated" / "dev")
    ext = pd.read_parquet(config.DATA_DIR / "kaggle" / "external_test.parquet")
    summary = {"kaggle_train_split": analyse(k["train"], "kaggle", out_dir), "simulated_train_split": analyse(s["train"], "simulated", out_dir)}
    comp = st.partition_comparison(k["train"], ext, "kaggle_train", "kaggle_external")
    comp.to_csv(out_dir / "partition_comparison_kaggle_train_vs_external.csv", index=False)
    # internal splits should be indistinguishable (sanity check for the splitter)
    comp_int = st.partition_comparison(k["train"], k["validation"], "train", "validation")
    comp_int.to_csv(out_dir / "partition_comparison_train_vs_validation.csv", index=False)
    summary["max_psi_train_vs_external"] = float(comp["psi"].max())
    summary["max_psi_train_vs_validation"] = float(comp_int["psi"].max())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    # partition comparison figure
    fig, ax = plt.subplots(figsize=(8, 3.5))
    c = comp.dropna(subset=["psi"])
    ax.bar(c["feature"], c["psi"], color=["#C44E52" if v > 0.25 else "#DD8452" if v > 0.1 else "#55A868" for v in c["psi"]])
    ax.axhline(0.1, ls="--", c="grey", lw=0.8)
    ax.axhline(0.25, ls="--", c="red", lw=0.8)
    ax.set_ylabel("PSI vs training split")
    ax.set_title("Kaggle training split vs Kaggle external test file")
    plt.xticks(rotation=45, ha="right")
    fig.savefig(config.FIGURES_DIR / "eda_partition_psi.png")
    plt.close(fig)
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
