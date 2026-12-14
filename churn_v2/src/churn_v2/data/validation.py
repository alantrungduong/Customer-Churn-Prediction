"""Schema and data-quality validation (dependency-free, explicit rules)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from churn_v2 import config


@dataclass
class ValidationReport:
    n_rows: int
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def validate_frame(
    df: pd.DataFrame,
    require_target: bool = True,
    allow_missing_features: bool = False,
) -> ValidationReport:
    """Validate a frame against the canonical schema.

    Errors make ``passed`` False (schema violations, invalid target values,
    unknown categories, out-of-domain values). Warnings are informational
    (duplicates, missing values when allowed).
    """
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict = {}
    required = list(config.RAW_FEATURES) + ([config.TARGET] if require_target else [])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        errors.append(f"missing columns: {missing_cols}")
        return ValidationReport(len(df), False, errors, warnings, stats)

    for c in config.NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[c]):
            errors.append(f"{c}: expected numeric dtype, got {df[c].dtype}")
            continue
        lo, hi = config.NUMERIC_DOMAINS[c]
        vals = df[c].dropna()
        n_out = int(((vals < lo) | (vals > hi)).sum())
        stats[f"{c}.out_of_domain"] = n_out
        if n_out:
            errors.append(f"{c}: {n_out} values outside [{lo}, {hi}]")
        if not np.isfinite(vals.to_numpy(dtype=float)).all():
            errors.append(f"{c}: non-finite values")

    for c in config.CATEGORICAL_FEATURES:
        vals = df[c].dropna().astype(str)
        unknown = sorted(set(vals.unique()) - set(config.CATEGORY_DOMAINS[c]))
        stats[f"{c}.unknown_categories"] = unknown
        if unknown:
            errors.append(f"{c}: unknown categories {unknown[:5]}")

    n_missing = df[config.RAW_FEATURES].isna().sum()
    stats["missing_by_column"] = {k: int(v) for k, v in n_missing.items() if v}
    if n_missing.sum():
        (warnings if allow_missing_features else errors).append(f"missing feature values: {int(n_missing.sum())}")

    if require_target:
        tgt = df[config.TARGET]
        bad = (~tgt.isin([0, 1])).sum()
        if bad:
            errors.append(f"target has {int(bad)} values outside {{0,1}}")
        stats["prevalence"] = float(tgt.mean())

    if config.ID_COL in df.columns:
        dup_ids = int(df[config.ID_COL].duplicated().sum())
        stats["duplicate_ids"] = dup_ids
        if dup_ids:
            warnings.append(f"{dup_ids} duplicate {config.ID_COL}")
    dup_rows = int(df[config.RAW_FEATURES + ([config.TARGET] if require_target else [])].duplicated().sum())
    stats["duplicate_feature_rows"] = dup_rows
    if dup_rows:
        warnings.append(f"{dup_rows} rows with identical features{'+target' if require_target else ''}")

    return ValidationReport(len(df), not errors, errors, warnings, stats)


def assert_valid(df: pd.DataFrame, **kw) -> ValidationReport:
    rep = validate_frame(df, **kw)
    if not rep.passed:
        raise ValueError("Data validation failed: " + "; ".join(rep.errors))
    return rep
