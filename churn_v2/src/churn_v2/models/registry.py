"""Model factory, default hyper-parameters and Optuna search spaces."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from catboost import CatBoostClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from churn_v2 import config
from churn_v2.features.engineering import ENGINEERED_CATEGORICAL, FeatureEngineer
from churn_v2.features.preprocessing import build_preprocessor
from churn_v2.features.selection import make_selector

MODEL_NAMES = ["dummy", "logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "catboost"]
BOOSTING = {"xgboost", "lightgbm", "catboost"}


def make_estimator(name: str, params: dict | None = None, seed: int = config.GLOBAL_SEED, n_jobs: int = 4):
    p = dict(params or {})
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logistic_regression":
        return LogisticRegression(max_iter=3000, random_state=seed, **{"C": 1.0, **p})
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **{"max_depth": 6, "min_samples_leaf": 50, **p})
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **{"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 20, **p})
    if name == "xgboost":
        return XGBClassifier(
            random_state=seed, n_jobs=n_jobs, tree_method="hist", eval_metric="logloss",
            **{"n_estimators": 400, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, **p},
        )
    if name == "lightgbm":
        return LGBMClassifier(
            random_state=seed, n_jobs=n_jobs, verbose=-1,
            **{"n_estimators": 400, "num_leaves": 31, "learning_rate": 0.05, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, **p},
        )
    if name == "catboost":
        return CatBoostClassifier(
            random_seed=seed, thread_count=n_jobs, verbose=False, allow_writing_files=False,
            **{"iterations": 400, "depth": 6, "learning_rate": 0.05, **p},
        )
    raise ValueError(name)


def scaler_for(name: str) -> str:
    return "standard" if name == "logistic_regression" else "none"


def make_sampler(method: str, seed: int, engineered: bool):
    if method in ("none", "class_weight"):
        return None
    if method == "random_over":
        return RandomOverSampler(random_state=seed)
    if method == "random_under":
        return RandomUnderSampler(random_state=seed)
    if method == "smotenc":
        cats = list(config.CATEGORICAL_FEATURES) + (ENGINEERED_CATEGORICAL if engineered else [])
        return SMOTENC(categorical_features=cats, random_state=seed)
    raise ValueError(method)


def class_weight_params(name: str, method: str, prevalence: float | None) -> dict:
    """Cost-sensitive learning via class weights (no data resampling)."""
    if method != "class_weight":
        return {}
    if name in {"logistic_regression", "decision_tree", "random_forest", "lightgbm"}:
        return {"class_weight": "balanced"}
    if name == "xgboost" and prevalence:
        return {"scale_pos_weight": (1 - prevalence) / prevalence}
    if name == "catboost":
        return {"auto_class_weights": "Balanced"}
    return {}


def build_pipeline(
    name: str,
    params: dict | None = None,
    engineered: bool = False,
    selector: str = "none",
    imbalance: str = "none",
    prevalence: float | None = None,
    seed: int = config.GLOBAL_SEED,
    n_jobs: int = 4,
):
    """FeatureEngineer -> [sampler] -> ColumnTransformer -> [selector] -> estimator.

    The sampler (if any) runs inside the pipeline, so it is applied to training
    folds only; ``predict``/``predict_proba`` never resample.
    """
    pre = build_preprocessor(engineered=engineered, scaler=scaler_for(name))
    fe, ct = pre.named_steps["fe"], pre.named_steps["ct"]
    est = make_estimator(name, {**(params or {}), **class_weight_params(name, imbalance, prevalence)}, seed, n_jobs)
    steps: list[tuple[str, Any]] = [("fe", fe)]
    sampler = make_sampler(imbalance, seed, engineered)
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps += [("ct", ct), ("select", make_selector(selector, random_state=seed, n_jobs=n_jobs)), ("model", est)]
    return ImbPipeline(steps)


# ------------------------------------------------------------------ Optuna spaces
def search_space(name: str) -> Callable:
    """Return ``f(trial) -> params``. Spaces are documented in the HPO report."""
    def lr(t):
        return {"C": t.suggest_float("C", 1e-3, 1e2, log=True)}

    def dt(t):
        return {
            "max_depth": t.suggest_int("max_depth", 2, 16),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 500, log=True),
            "criterion": t.suggest_categorical("criterion", ["gini", "entropy"]),
        }

    def rf(t):
        return {
            "n_estimators": t.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": t.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 200, log=True),
            "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }

    def xgb(t):
        return {
            "n_estimators": t.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": t.suggest_int("max_depth", 2, 8),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": t.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": t.suggest_float("min_child_weight", 1, 50, log=True),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }

    def lgbm(t):
        return {
            "n_estimators": t.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": t.suggest_int("num_leaves", 7, 127, log=True),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_child_samples": t.suggest_int("min_child_samples", 5, 300, log=True),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }

    def cat(t):
        return {
            "iterations": t.suggest_int("iterations", 100, 600, step=50),
            "depth": t.suggest_int("depth", 3, 8),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 20, log=True),
        }

    spaces = {"logistic_regression": lr, "decision_tree": dt, "random_forest": rf, "xgboost": xgb, "lightgbm": lgbm, "catboost": cat}
    if name not in spaces:
        raise ValueError(f"no search space for {name}")
    return spaces[name]


@dataclass
class ExperimentSpec:
    model: str
    params: dict = field(default_factory=dict)
    engineered: bool = False
    selector: str = "none"
    imbalance: str = "none"

    def key(self) -> str:
        return f"{self.model}|fe={int(self.engineered)}|sel={self.selector}|imb={self.imbalance}"
