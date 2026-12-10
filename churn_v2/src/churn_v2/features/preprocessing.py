"""Preprocessing pipelines (fold-safe: every statistic is learnt in ``fit``)."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from churn_v2 import config
from churn_v2.features.engineering import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, FeatureEngineer


def feature_lists(engineered: bool) -> tuple[list[str], list[str]]:
    num = list(config.NUMERIC_FEATURES) + (ENGINEERED_NUMERIC if engineered else [])
    cat = list(config.CATEGORICAL_FEATURES) + (ENGINEERED_CATEGORICAL if engineered else [])
    return num, cat


def build_preprocessor(
    engineered: bool = False,
    scaler: str = "standard",
    categorical: str = "onehot",
) -> Pipeline:
    """Return ``FeatureEngineer -> ColumnTransformer``.

    * numeric: median imputation + scaling (``standard`` | ``robust`` | ``none``)
    * categorical: most-frequent imputation + one-hot (``handle_unknown='ignore'``)
      or ordinal encoding with the business order for ordered categories and
      unknown values mapped to -1.

    No arbitrary label encoding is used for nominal variables.
    """
    num, cat = feature_lists(engineered)
    scale = {"standard": StandardScaler(), "robust": RobustScaler(), "none": "passthrough"}[scaler]
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", scale)])
    if categorical == "onehot":
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop=None, min_frequency=None)
    elif categorical == "ordinal":
        cats = [
            config.ORDINAL_FEATURES.get(c, config.CATEGORY_DOMAINS.get(c))
            for c in cat
        ]
        # engineered bins have a natural order too
        from churn_v2.features.engineering import SPEND_LABELS, TENURE_LABELS

        order = {"tenure_group": TENURE_LABELS, "spend_group": SPEND_LABELS}
        cats = [order.get(c, k) for c, k in zip(cat, cats)]
        enc = OrdinalEncoder(categories=cats, handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        raise ValueError(categorical)
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", enc)])
    ct = ColumnTransformer(
        [("num", num_pipe, num), ("cat", cat_pipe, cat)],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    ct.set_output(transform="pandas")
    return Pipeline([("fe", FeatureEngineer(enabled=engineered)), ("ct", ct)])
