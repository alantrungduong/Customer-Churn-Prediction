"""Cross-validation, Optuna HPO and final fitting with validation early stopping."""
from __future__ import annotations

import time
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from churn_v2 import config
from churn_v2.features.selection import selected_names, selection_stability
from churn_v2.models.registry import BOOSTING, ExperimentSpec, build_pipeline, search_space

warnings.filterwarnings("ignore", category=UserWarning)


def cross_validate_spec(
    spec: ExperimentSpec,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    seed: int = config.GLOBAL_SEED,
    n_jobs: int = 4,
    collect_selection: bool = False,
) -> dict:
    """Stratified K-fold CV on *training data only*. Returns fold scores and
    out-of-fold probabilities (used for stacking-safe analyses)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    prevalence = float(y.mean())
    aucs, ll, oof = [], [], np.full(len(y), np.nan)
    sel_sets, fit_times = [], []
    for tr, va in skf.split(X, y):
        pipe = build_pipeline(spec.model, spec.params, spec.engineered, spec.selector, spec.imbalance, prevalence, seed, n_jobs)
        t0 = time.perf_counter()
        pipe.fit(X.iloc[tr], y.iloc[tr])
        fit_times.append(time.perf_counter() - t0)
        p = pipe.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        aucs.append(roc_auc_score(y.iloc[va], p))
        from sklearn.metrics import log_loss

        ll.append(log_loss(y.iloc[va], np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]))
        if collect_selection and spec.selector != "none":
            names = pipe.named_steps["ct"].get_feature_names_out()
            sel_sets.append(set(selected_names(pipe.named_steps["select"], names)))
    out = {
        "cv_auc_mean": float(np.mean(aucs)),
        "cv_auc_std": float(np.std(aucs, ddof=1)),
        "cv_logloss_mean": float(np.mean(ll)),
        "cv_fold_auc": [float(a) for a in aucs],
        "fit_time_mean_s": float(np.mean(fit_times)),
        "oof": oof,
    }
    if sel_sets:
        out["selected_sets"] = [sorted(s) for s in sel_sets]
        out["n_selected_mean"] = float(np.mean([len(s) for s in sel_sets]))
        out["selection_stability_jaccard"] = selection_stability(sel_sets)
    return out


def optimise(
    spec: ExperimentSpec,
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int,
    timeout_s: int,
    n_splits: int = 3,
    seed: int = config.GLOBAL_SEED,
    n_jobs: int = 4,
) -> dict:
    """Optuna TPE search maximising mean CV ROC-AUC on the training split.

    Validation, calibration and test splits are not passed to this function,
    so they cannot influence hyper-parameters.
    """
    space = search_space(spec.model)

    def objective(trial):
        params = space(trial)
        s = ExperimentSpec(spec.model, params, spec.engineered, spec.selector, spec.imbalance)
        res = cross_validate_spec(s, X, y, n_splits=n_splits, seed=seed, n_jobs=n_jobs)
        trial.set_user_attr("cv_auc_std", res["cv_auc_std"])
        return res["cv_auc_mean"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, timeout=timeout_s, show_progress_bar=False)
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "duration", "state"))
    return {
        "best_params": study.best_params,
        "best_cv_auc": float(study.best_value),
        "n_trials_completed": int(len([t for t in study.trials if t.state.name == "COMPLETE"])),
        "elapsed_s": float(time.perf_counter() - t0),
        "trials": trials,
    }


def fit_final(
    spec: ExperimentSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    seed: int = config.GLOBAL_SEED,
    n_jobs: int = 4,
    early_stopping_rounds: int = 50,
):
    """Fit on train. Boosting models early-stop on the **validation** split
    (never on test). Returns the fitted pipeline and fit metadata."""
    prevalence = float(y_train.mean())
    pipe = build_pipeline(spec.model, spec.params, spec.engineered, spec.selector, spec.imbalance, prevalence, seed, n_jobs)
    meta = {"early_stopping": False}
    t0 = time.perf_counter()
    if spec.model in BOOSTING and X_val is not None:
        # fit preprocessing (and sampler) on train only, then transform validation
        from imblearn.pipeline import Pipeline as ImbPipeline

        steps = pipe.steps[:-1]
        # explicit step-by-step fit so the resampled labels are kept
        Xtr, yr = X_train, y_train
        for _, step in steps:
            if step == "passthrough":
                continue
            if hasattr(step, "fit_resample"):
                Xtr, yr = step.fit_resample(Xtr, yr)
            else:
                Xtr = step.fit(Xtr, yr).transform(Xtr)
        pre = ImbPipeline(steps)  # samplers are skipped at transform/predict time
        Xva = pre.transform(X_val)
        est = pipe.steps[-1][1]
        if spec.model == "xgboost":
            est.set_params(early_stopping_rounds=early_stopping_rounds)
            est.fit(Xtr, yr, eval_set=[(Xva, y_val)], verbose=False)
            meta.update(early_stopping=True, best_iteration=int(est.best_iteration))
        elif spec.model == "lightgbm":
            from lightgbm import early_stopping, log_evaluation

            est.fit(Xtr, yr, eval_set=[(Xva, y_val)], callbacks=[early_stopping(early_stopping_rounds, verbose=False), log_evaluation(-1)])
            meta.update(early_stopping=True, best_iteration=int(est.best_iteration_ or est.n_estimators))
        else:
            est.set_params(od_type="Iter", od_wait=early_stopping_rounds, use_best_model=True)
            est.fit(Xtr, yr, eval_set=(Xva, y_val))
            meta.update(early_stopping=True, best_iteration=int(est.get_best_iteration()))
        pipe = ImbPipeline(steps + [("model", est)])
    else:
        pipe.fit(X_train, y_train)
    meta["fit_time_s"] = float(time.perf_counter() - t0)
    return pipe, meta
