"""Feature engineering, leak-free preprocessing pipelines, and feature selection helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from src.data_loader import TARGET_COL

ENGINEERED_FEATURES: list[str] = [
    "prev_grade_avg",
    "grade_trend",
    "parent_edu_avg",
    "total_alc",
]

POLY_CANDIDATE_FEATURES: list[str] = [
    "G1",
    "G2",
    "prev_grade_avg",
    "grade_trend",
    "absences",
    "failures",
]


def add_engineered_features(
    df: pd.DataFrame, include_grade_features: bool = True
) -> pd.DataFrame:
    """Create deterministic row-wise domain features without target leakage.

    Args:
        df: Input DataFrame containing raw UCI student attributes.
        include_grade_features: Whether G1/G2-derived features are included
            (set False for pre-term early-warning experiments).
    """
    out = df.copy()
    if include_grade_features and {"G1", "G2"}.issubset(out.columns):
        out["prev_grade_avg"] = (out["G1"] + out["G2"]) / 2.0
        out["grade_trend"] = out["G2"] - out["G1"]
    if {"Medu", "Fedu"}.issubset(out.columns):
        out["parent_edu_avg"] = (out["Medu"] + out["Fedu"]) / 2.0
    if {"Dalc", "Walc"}.issubset(out.columns):
        out["total_alc"] = out["Dalc"] + out["Walc"]
    return out


def get_feature_groups(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split feature columns into numeric and categorical lists."""
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer with imputation, optional scaling, and one-hot encoding."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        verbose_feature_names_out=True,
    )


def build_polynomial_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    poly_features: list[str] | None = None,
    degree: int = 2,
) -> ColumnTransformer:
    """Build a preprocessor that adds degree-2 polynomial terms on key continuous predictors."""
    candidates = poly_features or POLY_CANDIDATE_FEATURES
    selected_poly = [col for col in candidates if col in numeric_features]
    remaining_num = [col for col in numeric_features if col not in selected_poly]

    transformers: list[tuple[str, object, list[str]]] = []
    if selected_poly:
        poly_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ]
        )
        transformers.append(("poly", poly_transformer, selected_poly))

    if remaining_num:
        num_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_transformer, remaining_num))

    if categorical_features:
        cat_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore", drop="if_binary", sparse_output=False
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_transformer, categorical_features))

    return ColumnTransformer(transformers=transformers, verbose_feature_names_out=True)


def compute_mutual_info_ranking(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute mutual information scores strictly on the training split to avoid leakage."""
    num_cols, cat_cols = get_feature_groups(X_train)
    preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
    X_encoded = preprocessor.fit_transform(X_train)
    feature_names = preprocessor.get_feature_names_out()
    mi_scores = mutual_info_regression(X_encoded, y_train, random_state=random_state)
    return (
        pd.DataFrame({"feature": feature_names, "mutual_info": mi_scores})
        .sort_values("mutual_info", ascending=False)
        .reset_index(drop=True)
    )


def prepare_modeling_dataframe(
    clean_df: pd.DataFrame, include_grade_features: bool = True
) -> tuple[pd.DataFrame, pd.Series]:
    """Return engineered feature matrix X and target vector y."""
    df_feat = add_engineered_features(
        clean_df, include_grade_features=include_grade_features
    )
    if not include_grade_features:
        drop_cols = [c for c in ["G1", "G2", TARGET_COL] if c in df_feat.columns]
    else:
        drop_cols = [TARGET_COL]
    X = df_feat.drop(columns=drop_cols)
    y = df_feat[TARGET_COL]
    return X, y
