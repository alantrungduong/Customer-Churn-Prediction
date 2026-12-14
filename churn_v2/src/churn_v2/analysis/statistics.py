"""Reusable EDA and statistical-analysis functions.

Design notes
------------
* With hundreds of thousands of rows almost any difference is "statistically
  significant"; every test is therefore reported with an **effect size** and
  conclusions are drawn from practical significance.
* Multiple testing: p-values are adjusted with Holm (FWER) and
  Benjamini-Hochberg (FDR).
* Numeric features here are bounded integers with non-normal shapes, so the
  primary location test is Mann-Whitney U (rank-based, no normality
  assumption) with the rank-biserial correlation as effect size; Welch's t-test
  (unequal variances) and Cohen's d are reported as a secondary view.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from churn_v2 import config


def describe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    num = df[config.NUMERIC_FEATURES]
    d = num.describe().T
    d["skewness"] = num.skew()
    d["excess_kurtosis"] = num.kurt()
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    d["iqr_outliers"] = ((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).sum()
    med = num.median()
    mad = (num - med).abs().median()
    robust_z = 0.6745 * (num - med) / mad.replace(0, np.nan)
    d["robust_z_gt_3.5"] = (robust_z.abs() > 3.5).sum()
    d["n_unique"] = num.nunique()
    return d


def describe_categorical(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in config.CATEGORICAL_FEATURES:
        vc = df[c].value_counts(normalize=True)
        for lvl, share in vc.items():
            rows.append({"feature": c, "level": lvl, "share": share, "n": int((df[c] == lvl).sum())})
    return pd.DataFrame(rows)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    ph = k / n
    den = 1 + z**2 / n
    c = (ph + z**2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h


def churn_rate_by(df: pd.DataFrame, col: str, bins=None) -> pd.DataFrame:
    key = pd.cut(df[col], bins) if bins is not None else df[col]
    g = df.groupby(key, observed=True)[config.TARGET].agg(["sum", "count"])
    out = []
    for lvl, r in g.iterrows():
        lo, hi = wilson_ci(int(r["sum"]), int(r["count"]))
        out.append({"feature": col, "level": str(lvl), "n": int(r["count"]), "churn_rate": r["sum"] / r["count"], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(out)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for rank, i in enumerate(order):
        running = min(running, p[i] * m / (m - rank))
        adj[i] = running
    return adj


def numeric_target_tests(df: pd.DataFrame) -> pd.DataFrame:
    y = df[config.TARGET].to_numpy()
    rows = []
    for c in config.NUMERIC_FEATURES:
        a, b = df.loc[y == 1, c].to_numpy(float), df.loc[y == 0, c].to_numpy(float)
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        rbc = 2 * mw.statistic / (len(a) * len(b)) - 1  # rank-biserial (P(a>b) - P(a<b))
        wt = stats.ttest_ind(a, b, equal_var=False)
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        rows.append(
            {
                "feature": c,
                "mean_churn": a.mean(),
                "mean_no_churn": b.mean(),
                "median_churn": np.median(a),
                "median_no_churn": np.median(b),
                "mannwhitney_p": mw.pvalue,
                "rank_biserial": rbc,
                "welch_t": wt.statistic,
                "welch_p": wt.pvalue,
                "cohens_d": (a.mean() - b.mean()) / pooled if pooled > 0 else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out["mannwhitney_p_holm"] = holm(out["mannwhitney_p"])
    out["mannwhitney_p_bh"] = benjamini_hochberg(out["mannwhitney_p"])
    out["effect_magnitude"] = pd.cut(out["rank_biserial"].abs(), [-1, 0.1, 0.3, 0.5, 1.01], labels=["negligible", "small", "medium", "large"]).astype(str)
    return out


def categorical_target_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in config.CATEGORICAL_FEATURES:
        table = pd.crosstab(df[c], df[config.TARGET])
        chi2, p, dof, expected = stats.chi2_contingency(table)
        n = table.to_numpy().sum()
        v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        rows.append({"feature": c, "chi2": chi2, "dof": dof, "p_value": p, "cramers_v": v, "min_expected_count": float(expected.min())})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"])
    out["p_bh"] = benjamini_hochberg(out["p_value"])
    out["effect_magnitude"] = pd.cut(out["cramers_v"], [-1, 0.1, 0.3, 0.5, 1.01], labels=["negligible", "small", "medium", "large"]).astype(str)
    return out


def categorical_association_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = config.CATEGORICAL_FEATURES
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            t = pd.crosstab(df[a], df[b])
            chi2 = stats.chi2_contingency(t)[0]
            v = np.sqrt(chi2 / (t.to_numpy().sum() * (min(t.shape) - 1)))
            m.loc[a, b] = m.loc[b, a] = v
    return m


def mutual_information(df: pd.DataFrame, seed: int = 0, sample: int = 50_000) -> pd.DataFrame:
    d = df.sample(min(sample, len(df)), random_state=seed)
    X = d[config.RAW_FEATURES].copy()
    disc = []
    for c in config.RAW_FEATURES:
        if c in config.CATEGORICAL_FEATURES:
            X[c] = X[c].astype("category").cat.codes
            disc.append(True)
        else:
            disc.append(bool(X[c].nunique() <= 31))  # bounded integer features
    mi = mutual_info_classif(X, d[config.TARGET], discrete_features=np.array(disc), random_state=seed)
    return pd.DataFrame({"feature": config.RAW_FEATURES, "mutual_information_nats": mi}).sort_values("mutual_information_nats", ascending=False)


def partition_comparison(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> pd.DataFrame:
    from churn_v2.monitoring.psi import fit_bins, psi

    rows = []
    for c in config.RAW_FEATURES:
        spec = fit_bins(a[c])
        if c in config.NUMERIC_FEATURES:
            ks = stats.ks_2samp(a[c], b[c])
            stat, p, test = ks.statistic, ks.pvalue, "KS"
        else:
            t = pd.crosstab(pd.concat([a[c], b[c]]), np.r_[np.zeros(len(a)), np.ones(len(b))])
            chi2, p, *_ = stats.chi2_contingency(t)
            stat, test = np.sqrt(chi2 / (t.to_numpy().sum() * (min(t.shape) - 1))), "Cramer's V"
        rows.append({"feature": c, "test": test, "statistic": stat, "p_value": p, "psi": psi(spec, b[c])["psi"], f"mean_{name_a}": a[c].mean() if c in config.NUMERIC_FEATURES else np.nan, f"mean_{name_b}": b[c].mean() if c in config.NUMERIC_FEATURES else np.nan})
    rows.append({"feature": config.TARGET, "test": "prevalence", "statistic": b[config.TARGET].mean() - a[config.TARGET].mean(), "p_value": np.nan, "psi": np.nan, f"mean_{name_a}": a[config.TARGET].mean(), f"mean_{name_b}": b[config.TARGET].mean()})
    return pd.DataFrame(rows)


def rule_purity(df: pd.DataFrame) -> pd.DataFrame:
    """Churn rate inside simple threshold rules - reveals deterministic labelling."""
    rules = {
        "contract_length == Monthly": df["contract_length"] == "Monthly",
        "support_calls > 5": df["support_calls"] > 5,
        "payment_delay_days > 20": df["payment_delay_days"] > 20,
        "total_spend < 500": df["total_spend"] < 500,
        "age > 50": df["age"] > 50,
    }
    rows = []
    for name, m in rules.items():
        rows.append({"rule": name, "coverage": m.mean(), "churn_rate_inside": df.loc[m, config.TARGET].mean(), "churn_rate_outside": df.loc[~m, config.TARGET].mean()})
    any_rule = np.zeros(len(df), bool)
    for m in list(rules.values())[:4]:
        any_rule |= m.to_numpy()
    rows.append({"rule": "ANY of first four rules", "coverage": any_rule.mean(), "churn_rate_inside": df.loc[any_rule, config.TARGET].mean(), "churn_rate_outside": df.loc[~any_rule, config.TARGET].mean()})
    return pd.DataFrame(rows)
