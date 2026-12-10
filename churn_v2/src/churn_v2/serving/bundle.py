"""Self-contained model bundle used identically offline and online.

A bundle contains the fitted preprocessing+model pipeline, the selected
probability calibrator, the decision threshold and the feature schema. Its
``predict_frame`` output makes the probability semantics explicit:

* ``probability_churn_raw`` - uncalibrated P(churn = 1 | x) from the model
* ``probability_churn``     - calibrated P(churn = 1 | x) (equals raw if no calibrator)
* ``predicted_class``       - 1 if probability_churn >= threshold else 0
* ``confidence``            - probability of the predicted class (NOT P(churn))
* ``threshold``             - the decision threshold used

This replaces the legacy wrapper, which returned max(p, 1 - p) under the
name "probability".
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn_v2 import config
from churn_v2.evaluation.calibration import ProbabilityCalibrator


class InferenceInputError(ValueError):
    """Raised when inputs cannot be scored safely (never silently defaulted)."""


@dataclass
class ModelBundle:
    pipeline: object
    calibrator: ProbabilityCalibrator
    threshold: float
    features: list[str] = field(default_factory=lambda: list(config.RAW_FEATURES))
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ checks
    def _positive_index(self) -> int:
        classes = list(self.pipeline.classes_)
        if 1 not in classes:
            raise RuntimeError(f"positive class 1 not in model classes {classes}")
        return classes.index(1)

    def validate_input(self, df: pd.DataFrame, allow_missing: bool = False) -> list[str]:
        """Return a list of warnings; raise InferenceInputError on hard errors."""
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise InferenceInputError(f"missing feature columns: {missing}")
        warnings = []
        for c in config.NUMERIC_FEATURES:
            if c not in df:
                continue
            vals = pd.to_numeric(df[c], errors="coerce")
            if (vals.isna() & df[c].notna()).any():
                raise InferenceInputError(f"{c}: non-numeric values")
            if vals.isna().any():
                if not allow_missing:
                    raise InferenceInputError(f"{c}: missing values")
                warnings.append(f"{c}: {int(vals.isna().sum())} missing values imputed")
        for c in config.CATEGORICAL_FEATURES:
            unknown = set(df[c].dropna().astype(str)) - set(config.CATEGORY_DOMAINS[c])
            if unknown:
                warnings.append(f"{c}: unknown categories {sorted(unknown)} encoded as all-zero one-hot")
        return warnings

    # ------------------------------------------------------------------ predict
    def predict_proba_raw(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.features].copy()
        for c in config.NUMERIC_FEATURES:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        for c in config.CATEGORICAL_FEATURES:
            X[c] = X[c].astype(object)
        p = self.pipeline.predict_proba(X)[:, self._positive_index()]
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise RuntimeError("model produced invalid probabilities")
        return p

    def predict_frame(self, df: pd.DataFrame, allow_missing: bool = False) -> pd.DataFrame:
        self.validate_input(df, allow_missing=allow_missing)
        raw = self.predict_proba_raw(df)
        cal = self.calibrator.transform(raw)
        cls = (cal >= self.threshold).astype(int)
        return pd.DataFrame(
            {
                "probability_churn_raw": raw,
                "probability_churn": cal,
                "predicted_class": cls,
                "confidence": np.where(cls == 1, cal, 1 - cal),
                "threshold": self.threshold,
            },
            index=df.index,
        )

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        meta_path = path.with_suffix(".json")
        meta_path.write_text(json.dumps({"threshold": self.threshold, "calibration": self.calibrator.method, "features": self.features, **self.metadata}, indent=2, default=str))
        return path

    @staticmethod
    def load(path: str | Path) -> "ModelBundle":
        obj = joblib.load(path)
        if not isinstance(obj, ModelBundle):
            raise TypeError("file does not contain a ModelBundle")
        return obj
