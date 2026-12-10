"""Population / Characteristic Stability Index.

PSI = sum_i (a_i - e_i) * ln(a_i / e_i), with e_i / a_i the share of the
reference / current population in bin i.

Implementation choices
----------------------
* Bins are learnt **once** on the reference data (quantile edges for numeric
  variables, observed levels for categorical ones) and stored, so every later
  comparison uses identical bins.
* The outer edges are -inf / +inf, so out-of-range current values fall into
  the first / last bin instead of being dropped.
* Missing values get their own bin; unseen categories go to an ``__OTHER__`` bin.
* Shares are floored at ``eps`` before the log to keep the index finite when a
  bin is empty in one population.

Common rules of thumb (PSI < 0.10 stable, 0.10-0.25 moderate shift, > 0.25
major shift) are industry heuristics, not statistical tests; thresholds are
configurable.

"CSI" here means the same index computed per input characteristic (feature).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "__MISSING__"
OTHER = "__OTHER__"


@dataclass
class BinSpec:
    kind: str  # "numeric" | "categorical"
    edges: list[float] = field(default_factory=list)
    levels: list[str] = field(default_factory=list)
    reference_shares: list[float] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)


def fit_bins(ref: pd.Series, n_bins: int = 10, eps: float = 1e-4) -> BinSpec:
    s = pd.Series(ref)
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        vals = s.dropna().astype(float)
        if vals.nunique() > n_bins:
            inner = np.unique(np.quantile(vals, np.linspace(0, 1, n_bins + 1))[1:-1])
        else:
            # low-cardinality numeric: one bin per observed value (midpoint edges), so
            # int vs float representations of the same value fall into the same bin
            u = np.sort(vals.unique())
            inner = (u[:-1] + u[1:]) / 2.0
        edges = [-np.inf, *inner.tolist(), np.inf]
        spec = BinSpec("numeric", edges=edges)
    else:
        levels = sorted(s.dropna().astype(str).unique().tolist())
        spec = BinSpec("categorical", levels=levels)
    counts = _counts(s, spec)
    spec.labels = list(counts.index)
    spec.reference_shares = (counts / counts.sum()).tolist()
    return spec


def _counts(s: pd.Series, spec: BinSpec) -> pd.Series:
    s = pd.Series(s)
    if spec.kind == "numeric":
        # bin index prefix keeps labels unique even when edges round to the same text
        labels = [f"b{i:02d}[{spec.edges[i]:.6g}, {spec.edges[i + 1]:.6g})" for i in range(len(spec.edges) - 1)]
        num = pd.to_numeric(s, errors="coerce")
        cut = pd.cut(num, spec.edges, labels=labels, right=False, include_lowest=True).astype(object)
        cut = cut.where(num.notna(), MISSING)
        order = labels + [MISSING]
    else:
        vals = s.astype(object).where(s.notna(), MISSING).astype(str)
        vals = vals.where(vals.isin(spec.levels + [MISSING]), OTHER)
        cut = vals
        order = spec.levels + [OTHER, MISSING]
    return cut.value_counts().reindex(order, fill_value=0)


def psi(spec: BinSpec, current: pd.Series, eps: float = 1e-4) -> dict:
    cur = _counts(current, spec)
    ref_shares = pd.Series(spec.reference_shares, index=spec.labels).reindex(cur.index, fill_value=0.0)
    e = np.maximum(ref_shares.to_numpy(float), eps)
    a = np.maximum((cur / max(cur.sum(), 1)).to_numpy(float), eps)
    contrib = (a - e) * np.log(a / e)
    return {
        "psi": float(contrib.sum()),
        "bins": pd.DataFrame({"bin": cur.index, "reference_share": ref_shares.to_numpy(), "current_share": cur.to_numpy() / max(cur.sum(), 1), "contribution": contrib}),
    }


def classify_psi(value: float, moderate: float = 0.10, major: float = 0.25) -> str:
    return "stable" if value < moderate else ("moderate" if value < major else "major")


class StabilityMonitor:
    """Fits reference bins for features and the model score, then reports PSI/CSI."""

    def __init__(self, features: list[str], n_bins: int = 10, moderate: float = 0.10, major: float = 0.25):
        self.features = features
        self.n_bins = n_bins
        self.moderate = moderate
        self.major = major
        self.specs: dict[str, BinSpec] = {}

    def fit(self, reference: pd.DataFrame, score: np.ndarray | None = None):
        for f in self.features:
            self.specs[f] = fit_bins(reference[f], self.n_bins)
        if score is not None:
            self.specs["__score__"] = fit_bins(pd.Series(score), self.n_bins)
        return self

    def report(self, current: pd.DataFrame, score: np.ndarray | None = None) -> pd.DataFrame:
        rows = []
        for name, spec in self.specs.items():
            if name == "__score__":
                if score is None:
                    continue
                val = psi(spec, pd.Series(score))["psi"]
                kind = "PSI (score)"
            else:
                val = psi(spec, current[name])["psi"]
                kind = "CSI (feature)"
            rows.append({"variable": name, "index": kind, "value": val, "status": classify_psi(val, self.moderate, self.major)})
        return pd.DataFrame(rows)

    def to_dict(self) -> dict:
        return {
            "n_bins": self.n_bins,
            "thresholds": {"moderate": self.moderate, "major": self.major},
            "specs": {k: v.__dict__ for k, v in self.specs.items()},
        }
