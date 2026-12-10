"""
Generic binary-classifier trainer with MLflow tracking (legacy pipeline).

Data handling (leakage-safe):
* ``prepare_data`` makes a stratified train / validation / test split
  (default 64 / 16 / 20).
* Categorical preprocessing (one-hot, ``handle_unknown="ignore"``) is fitted on
  the TRAINING split only and bundled with the estimator in a sklearn Pipeline.
* Boosting models early-stop on the VALIDATION split. The test split is used
  only for final metrics and plots; it never influences fitting.

Probability semantics of the logged pyfunc model (``BinaryClassifierWrapper``):
* ``predict(df)``                               -> class labels
* ``predict(df, params={"return_probs": True})`` -> P(churn = 1) (positive class)
* ``predict(df, params={"return_both": True})``  -> DataFrame with
  ``probability_churn``, ``predicted_class``, ``confidence`` (probability of the
  predicted class), ``threshold`` and ``prediction`` (decoded label).
Earlier versions returned max(p, 1 - p) under the name "probability"; that
value is now exposed only as ``confidence``.
"""
from pathlib import Path

# Figures are built with matplotlib.figure.Figure (no pyplot): no GUI backend
# is selected, so plotting works on headless workers and is thread-safe.
from matplotlib.figure import Figure
import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from loguru import logger
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.mlflow_utils.experiment_tracker import ExperimentTracker

# Marker checked by the serving adapter: models without it are legacy models
# whose "probability" was max(p, 1 - p) and must not be served as P(churn).
PROBABILITY_SEMANTICS = "positive_class"
DEFAULT_EARLY_STOPPING_ROUNDS = 50


class BinaryClassifierWrapper(mlflow.pyfunc.PythonModel):  # type:ignore
    """Generic wrapper for binary classification models"""

    def __init__(self, model, model_type, feature_names, label_encoder=None, feature_encoders=None, threshold: float = 0.5):
        self.model = model
        self.model_type = model_type
        self.feature_names = feature_names
        self.label_encoder = label_encoder
        # Only used by models trained before preprocessing moved into the
        # sklearn Pipeline; new models pass None.
        self.feature_encoders = feature_encoders or {}
        self.threshold = threshold
        # Instance attribute (pickled with the model) so legacy pickles, which
        # lack it, are detectable regardless of the code version that loads them.
        self.probability_semantics = PROBABILITY_SEMANTICS

    def _positive_class_index(self) -> int:
        classes = list(getattr(self.model, "classes_", [0, 1]))
        if len(classes) != 2:
            raise RuntimeError(f"expected a binary classifier, got classes {classes}")
        return classes.index(1) if 1 in classes else 1

    def predict_proba_churn(self, model_input: pd.DataFrame) -> np.ndarray:
        """P(churn = 1) for each row."""
        df = model_input.copy()
        for col, encoder in self.feature_encoders.items():
            if col in df.columns:
                df[col] = encoder.transform(df[col].astype(str))
        X = df[self.feature_names]
        return self.model.predict_proba(X)[:, self._positive_class_index()]

    def predict(self, context, model_input, params=None):  # type:ignore
        params = params or {}
        p = self.predict_proba_churn(model_input)
        predicted_class = (p >= self.threshold).astype(int)
        labels = self.label_encoder.inverse_transform(predicted_class) if self.label_encoder is not None else predicted_class

        if params.get("return_both", False):
            return pd.DataFrame(
                {
                    "probability_churn": p,
                    "predicted_class": predicted_class,
                    "confidence": np.where(predicted_class == 1, p, 1 - p),
                    "threshold": self.threshold,
                    "prediction": labels,
                }
            )
        if params.get("return_probs", False):
            return p
        return labels


class GenericBinaryClassifierTrainer:
    """Generic trainer for multiple binary classification algorithms"""

    SUPPORTED_MODELS = {
        'random_forest': RandomForestClassifier,
        'decision_tree': DecisionTreeClassifier,
        'logistic_regression': LogisticRegression,
        'xgboost': XGBClassifier,
        'lightgbm': LGBMClassifier,
        'catboost': CatBoostClassifier,
    }

    def __init__(
        self,
        config: dict,
        experiment_tracker: ExperimentTracker,
        model_type: str
    ):
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"model_type must be one of {list(self.SUPPORTED_MODELS.keys())}, "
                f"got '{model_type}'"
            )

        self.config = config
        self.tracker = experiment_tracker
        self.model_type = model_type
        self.model = None           # fitted sklearn Pipeline (preprocess + estimator)
        self.estimator = None       # fitted estimator alone
        self.preprocessor = None
        self.feature_names = None
        self.fit_info: dict = {}

    # ------------------------------------------------------------------ data
    def prepare_data(
        self,
        data: pd.DataFrame,
        target_col: str,
        feature_cols: list[str] | None = None,
        test_size: float = 0.2,
        val_size: float = 0.2,
        random_state: int = 42
    ) -> tuple:
        """Stratified train / validation / test split.

        ``test_size`` is the fraction of all rows held out for testing;
        ``val_size`` is the fraction of the remaining rows used for validation
        (defaults give 64 / 16 / 20).

        Returns ``(X_train, X_val, X_test, y_train, y_val, y_test)``.
        """
        logger.info(f"Preparing training data for {self.model_type}...")

        if feature_cols is None:
            feature_cols = [col for col in data.columns if col != target_col]

        self.feature_names = list(feature_cols)
        X = data[self.feature_names]
        y = data[target_col]

        X_trval, X_test, y_trval, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_trval, y_trval, test_size=val_size, random_state=random_state, stratify=y_trval
        )

        logger.info(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")
        logger.info(f"Class distribution - Train: {y_train.value_counts().to_dict()}")
        logger.info(f"Class distribution - Validation: {y_val.value_counts().to_dict()}")
        logger.info(f"Class distribution - Test: {y_test.value_counts().to_dict()}")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def _build_preprocessor(self, X_train: pd.DataFrame) -> ColumnTransformer:
        """One-hot encode object/category columns; pass numeric columns through.

        Fitted on the training split only. Unseen categories at inference map
        to an all-zero one-hot block instead of raising.
        """
        cat_cols = X_train.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
        num_cols = [c for c in X_train.columns if c not in cat_cols]
        pre = ColumnTransformer(
            [
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ("numeric", "passthrough", num_cols),
            ],
            verbose_feature_names_out=False,
        )
        pre.set_output(transform="pandas")
        return pre

    # ------------------------------------------------------------------ train
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        params: dict | None = None,
        X_test: pd.DataFrame | None = None,
        y_test: pd.Series | None = None,
    ):
        """
        Train a binary classifier with MLflow tracking.

        Args:
            X_train, y_train: training split (fits preprocessing and model)
            X_val, y_val:     validation split (early stopping + model selection metrics)
            params:           model parameters (None = use config[model_type])
            X_test, y_test:   optional test split, used ONLY for final metrics/plots

        Returns:
            Fitted sklearn Pipeline (preprocessing + estimator)
        """
        logger.info(f"Starting {self.model_type} model training...")

        if params is None:
            params = self.config.get(self.model_type, {})
        params = dict(params)

        if self.feature_names is None:
            raise ValueError("Please prepare the data before training")

        # Disable post-training metrics and dataset logging to avoid
        # MLflow 3.x running expensive cross-validation internally
        mlflow.sklearn.autolog(  # type:ignore
            log_models=False,
            log_post_training_metrics=False,
            log_datasets=False,
        )

        X_train = X_train[self.feature_names]
        X_val = X_val[self.feature_names]
        self.preprocessor = self._build_preprocessor(X_train)
        Xtr = self.preprocessor.fit_transform(X_train)
        Xva = self.preprocessor.transform(X_val)

        model_class = self.SUPPORTED_MODELS[self.model_type]
        early_stopping_rounds = int(params.pop("early_stopping_rounds", DEFAULT_EARLY_STOPPING_ROUNDS))
        if self.model_type == 'xgboost':
            # xgboost >= 2: early stopping is a constructor argument
            params["early_stopping_rounds"] = early_stopping_rounds
        estimator = model_class(**params)

        if self.model_type == 'catboost':
            # od_type/od_wait/use_best_model act on this VALIDATION eval_set
            estimator.fit(Xtr, y_train, eval_set=(Xva, y_val))
            self.fit_info["best_iteration"] = int(estimator.get_best_iteration() or 0)
        elif self.model_type == 'lightgbm':
            from lightgbm import early_stopping, log_evaluation
            estimator.fit(
                Xtr, y_train,
                eval_set=[(Xva, y_val)],
                callbacks=[early_stopping(early_stopping_rounds, verbose=False), log_evaluation(period=-1)],
            )
            self.fit_info["best_iteration"] = int(estimator.best_iteration_ or estimator.n_estimators)
        elif self.model_type == 'xgboost':
            estimator.fit(Xtr, y_train, eval_set=[(Xva, y_val)], verbose=False)
            self.fit_info["best_iteration"] = int(estimator.best_iteration)
        else:
            estimator.fit(Xtr, y_train)

        self.estimator = estimator
        # Pipeline assembled from already-fitted steps (not refitted).
        self.model = Pipeline([("preprocess", self.preprocessor), ("model", estimator)])

        if "best_iteration" in self.fit_info:
            self.tracker.log_metric("best_iteration", self.fit_info["best_iteration"])

        # In-sample metrics: diagnostic only, never used for model selection.
        train_pred = self.model.predict(X_train)
        self.tracker.log_metric("train_accuracy", accuracy_score(y_train, train_pred))
        self.tracker.log_metric("training_f1_score", f1_score(y_train, train_pred))

        # Validation metrics: used by the retraining DAG to rank candidates.
        val_metrics = self._split_metrics(X_val, y_val, prefix="val")
        self.tracker.log_metrics(val_metrics)
        logger.info(f"Validation metrics: {val_metrics}")
        self.fit_info.update(val_metrics)

        if X_test is not None and y_test is not None:
            test_metrics = self._split_metrics(X_test[self.feature_names], y_test, prefix="test")
            self.tracker.log_metrics(test_metrics)
            logger.info(f"Test metrics (final, not used for fitting/selection): {test_metrics}")
            self.fit_info.update(test_metrics)
            self._log_plots(X_test[self.feature_names], y_test)

        self._log_feature_importance()
        return self.model

    def _split_metrics(self, X: pd.DataFrame, y: pd.Series, prefix: str) -> dict:
        p = self.model.predict_proba(X)[:, list(self.model.classes_).index(1)]
        pred = (p >= 0.5).astype(int)
        out = {
            f"{prefix}_accuracy": float(accuracy_score(y, pred)),
            f"{prefix}_f1_score": float(f1_score(y, pred, zero_division=0)),
        }
        out[f"{prefix}_roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
        return out

    def _log_feature_importance(self):
        """Log feature importance metrics based on model type"""
        importance_dict = {}
        names = list(self.preprocessor.get_feature_names_out())

        if self.model_type in ['random_forest', 'decision_tree', 'xgboost', 'lightgbm', 'catboost']:
            if hasattr(self.estimator, 'feature_importances_'):
                importance_dict = dict(zip(names, self.estimator.feature_importances_))  # type:ignore
        elif self.model_type == 'logistic_regression':
            if hasattr(self.estimator, 'coef_'):
                importance_dict = dict(zip(names, np.abs(self.estimator.coef_[0])))  # type:ignore

        if importance_dict:
            sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:10]
            for feature, score in sorted_importance:
                self.tracker.log_metric(f"feature_importance/{feature}", float(score))  # type:ignore
            logger.info("Feature importance logged")

    def _log_plots(self, X_test: pd.DataFrame, y_test: pd.Series):
        """Confusion matrix + ROC curve on the TEST split (final evaluation only)."""
        y_prob = self.model.predict_proba(X_test)[:, list(self.model.classes_).index(1)]
        y_pred = (y_prob >= 0.5).astype(int)

        cm_fig = Figure(figsize=(6, 5))
        ax = cm_fig.subplots()
        ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot(ax=ax, colorbar=False)
        ax.set_title(f"Confusion Matrix — {self.model_type} (test)")
        mlflow.log_figure(cm_fig, "plots/confusion_matrix.png")

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_fig = Figure(figsize=(6, 5))
        ax = roc_fig.subplots()
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.4f}")
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve — {self.model_type} (test)")
        ax.legend()
        mlflow.log_figure(roc_fig, "plots/roc_curve.png")
        logger.info("Test-split plots logged")

    # ------------------------------------------------------------------ save
    def build_wrapper(self, label_encoder=None) -> BinaryClassifierWrapper:
        if self.model is None:
            raise ValueError("Model not trained.")
        return BinaryClassifierWrapper(
            model=self.model,
            model_type=self.model_type,
            feature_names=self.feature_names,
            label_encoder=label_encoder,
        )

    def save_model(
        self,
        model_name: str,
        input_example: pd.DataFrame,
        label_encoder=None,
        feature_encoders=None,
    ):
        """Log the wrapped Pipeline as an MLflow pyfunc model under ``model_name``.

        ``feature_encoders`` is accepted for backward compatibility and ignored:
        preprocessing is part of the fitted Pipeline.
        """
        if feature_encoders:
            logger.warning("feature_encoders ignored: preprocessing is part of the fitted Pipeline")
        wrapper = self.build_wrapper(label_encoder=label_encoder)

        # Declare numeric inputs as double: MLflow schema enforcement refuses
        # float64 -> int64 but accepts int -> double, and the serving API sends
        # floats. An int-typed example would make every API call fail.
        input_example = input_example.copy()
        num_cols = input_example.select_dtypes(include="number").columns
        input_example[num_cols] = input_example[num_cols].astype("float64")

        prediction = wrapper.predict(context=None, model_input=input_example)
        # Params must be declared in the signature, otherwise MLflow drops them
        # at inference time and return_probs would silently be ignored.
        signature = infer_signature(input_example, prediction, params={"return_probs": False, "return_both": False})

        SRC_PATH = Path(__file__).resolve().parents[2]
        logger.info(f"Saving {self.model_type} model as '{model_name}'...")
        mlflow.pyfunc.log_model(
            python_model=wrapper,
            artifact_path=model_name,
            signature=signature,
            input_example=input_example.iloc[:3],
            code_paths=[str(SRC_PATH / 'src')]
        )
