"""Leakage-safe data splitting with manifests and overlap assertions.

Protocol (see docs/v2/EXPERIMENTAL_PROTOCOL.md):

    development data  ->  train (60%) | validation (15%) | calibration (10%) | locked test (15%)

* ``train``        - model fitting and cross-validated HPO / feature selection
* ``validation``   - early stopping, model selection, threshold selection
* ``calibration``  - fitting the probability calibrator only
* ``test``         - opened once, at the end, for the final report

Each split is identified by a manifest that stores row ids, a content hash of
the rows and class counts, so any later run can prove it used the same split.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from churn_v2 import config

DEFAULT_FRACTIONS = {"train": 0.60, "validation": 0.15, "calibration": 0.10, "test": 0.15}
SPLIT_NAMES = tuple(DEFAULT_FRACTIONS)


def frame_hash(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    """Order-sensitive SHA-256 of the given columns (deterministic)."""
    cols = cols or list(df.columns)
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df[cols], index=False).to_numpy().tobytes())
    return h.hexdigest()


@dataclass
class SplitResult:
    frames: dict[str, pd.DataFrame]
    manifest: dict

    def __getitem__(self, k: str) -> pd.DataFrame:
        return self.frames[k]


def stratified_split(
    df: pd.DataFrame,
    seed: int = config.GLOBAL_SEED,
    fractions: dict[str, float] | None = None,
    target: str = config.TARGET,
    dataset_name: str = "unknown",
    dataset_sha256: str | None = None,
) -> SplitResult:
    """Sequential stratified splits; deterministic for a given seed and input order."""
    fr = dict(fractions or DEFAULT_FRACTIONS)
    if abs(sum(fr.values()) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    if config.ID_COL in df.columns and df[config.ID_COL].duplicated().any():
        raise ValueError("ids must be unique before splitting (use group-aware splitting)")
    remaining = df.reset_index(drop=True)
    frames: dict[str, pd.DataFrame] = {}
    remaining_frac = 1.0
    names = list(fr)
    for i, name in enumerate(names[:-1]):
        share = fr[name] / remaining_frac
        sss = StratifiedShuffleSplit(n_splits=1, train_size=share, random_state=seed + i)
        take, rest = next(sss.split(remaining, remaining[target]))
        frames[name] = remaining.iloc[np.sort(take)].reset_index(drop=True)
        remaining = remaining.iloc[np.sort(rest)].reset_index(drop=True)
        remaining_frac -= fr[name]
    frames[names[-1]] = remaining
    assert_disjoint(frames)
    manifest = build_manifest(frames, seed=seed, fractions=fr, dataset_name=dataset_name, dataset_sha256=dataset_sha256)
    return SplitResult(frames, manifest)


def assert_disjoint(frames: dict[str, pd.DataFrame], id_col: str = config.ID_COL) -> None:
    """Raise if any id appears in more than one split."""
    seen: dict[str, str] = {}
    for name, f in frames.items():
        for i in f[id_col].astype(str):
            if i in seen:
                raise AssertionError(f"id {i} appears in both '{seen[i]}' and '{name}'")
            seen[i] = name


def build_manifest(frames, seed, fractions, dataset_name, dataset_sha256) -> dict:
    out = {
        "dataset": dataset_name,
        "dataset_sha256": dataset_sha256,
        "seed": seed,
        "fractions": fractions,
        "splits": {},
    }
    for name, f in frames.items():
        out["splits"][name] = {
            "n_rows": int(len(f)),
            "n_positive": int(f[config.TARGET].sum()),
            "prevalence": float(f[config.TARGET].mean()),
            "ids_sha256": hashlib.sha256("\n".join(f[config.ID_COL].astype(str)).encode()).hexdigest(),
            "content_sha256": frame_hash(f, [config.ID_COL, *config.RAW_FEATURES, config.TARGET]),
        }
    return out


def save_split(result: SplitResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, f in result.frames.items():
        f.to_parquet(out_dir / f"{name}.parquet", index=False)
    path = out_dir / "split_manifest.json"
    path.write_text(json.dumps(result.manifest, indent=2))
    return path


def load_split(out_dir: Path, verify: bool = True) -> SplitResult:
    manifest = json.loads((out_dir / "split_manifest.json").read_text())
    frames = {n: pd.read_parquet(out_dir / f"{n}.parquet") for n in manifest["splits"]}
    if verify:
        for n, f in frames.items():
            got = frame_hash(f, [config.ID_COL, *config.RAW_FEATURES, config.TARGET])
            if got != manifest["splits"][n]["content_sha256"]:
                raise ValueError(f"split '{n}' content hash mismatch - data was modified")
        assert_disjoint(frames)
    return SplitResult(frames, manifest)


class TestSetGuard:
    __test__ = False  # not a pytest test class
    """Records every access to the locked test split.

    Experiment code obtains the test frame only via :meth:`open`, which logs
    the caller's purpose. The access log is written next to the results so the
    final report can show the test set was opened only for final evaluation.
    """

    # "descriptive_stability": post-hoc PSI/CSI of the frozen final bundle; it may not
    # change any modelling decision and is logged like every other access.
    ALLOWED_PURPOSES = {"final_evaluation", "descriptive_stability"}

    def __init__(self, frame: pd.DataFrame, log_path: Path | None = None):
        self._frame = frame
        self.log_path = log_path
        self.accesses: list[str] = []

    def open(self, purpose: str) -> pd.DataFrame:
        if purpose not in self.ALLOWED_PURPOSES:
            raise PermissionError(f"locked test set may not be used for '{purpose}'")
        self.accesses.append(purpose)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps({"purpose": purpose, "n_rows": len(self._frame)}) + "\n")
        return self._frame.copy()
