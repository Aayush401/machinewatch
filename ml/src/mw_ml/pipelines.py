"""Sklearn pipeline builders for Stage 3 models and feature sets."""

from __future__ import annotations

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from mw_ml.features import VALID_FEATURE_SETS, VALID_TYPES, get_numeric_columns

VALID_MODELS = ("dummy", "logreg", "rf", "xgb", "lgbm")
DETERMINISTIC_MODELS = frozenset({"dummy", "logreg"})


def build_pipeline(
    model_name: str,
    feature_set: str,
    seed: int = 0,
    *,
    scale_pos_weight: float = 1.0,
) -> Pipeline:
    """Build an unfitted sklearn Pipeline for a given model, feature set, and random seed."""
    if model_name not in VALID_MODELS:
        raise ValueError(
            f"Unknown model_name {model_name!r}; expected one of {list(VALID_MODELS)}."
        )
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(
            f"Unknown feature_set {feature_set!r}; expected one of {list(VALID_FEATURE_SETS)}."
        )

    numeric_cols = list(get_numeric_columns(feature_set))
    numeric_transformer = StandardScaler() if model_name == "logreg" else "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "type",
                OneHotEncoder(
                    categories=[list(VALID_TYPES)],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["Type"],
            ),
            ("num", numeric_transformer, numeric_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    # Preserve feature names across ColumnTransformer -> classifier (prevents LightGBM warnings).
    preprocessor.set_output(transform="pandas")

    if model_name == "dummy":
        clf = DummyClassifier(strategy="prior", random_state=seed)
    elif model_name == "logreg":
        clf = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
    elif model_name == "rf":
        clf = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=seed,
        )
    elif model_name == "xgb":
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            tree_method="hist",
            scale_pos_weight=scale_pos_weight,
            n_jobs=1,
            random_state=seed,
            eval_metric="logloss",
        )
    else:  # model_name == "lgbm"
        clf = LGBMClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            n_jobs=1,
            verbose=-1,
            random_state=seed,
        )

    return Pipeline(
        [
            ("preprocess", preprocessor),
            ("clf", clf),
        ]
    )
