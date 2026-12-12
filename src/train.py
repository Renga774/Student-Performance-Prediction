"""End-to-end training, hyperparameter tuning, model comparison, and artifact persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src import MODELS_DIR, OUTPUTS_DIR, VIZ_DIR
from src.data_loader import (
    RAW_MATH_CSV,
    TARGET_COL,
    inspect_and_clean_data,
    load_raw_data,
    save_processed_datasets,
)
from src.evaluate import (
    compute_raw_permutation_importance,
    compute_regression_metrics,
    evaluate_pipeline,
    extract_model_feature_importances,
    save_eda_visualizations,
    save_modeling_visualizations,
)
from src.preprocessing import (
    build_polynomial_preprocessor,
    build_preprocessor,
    compute_mutual_info_ranking,
    get_feature_groups,
    prepare_modeling_dataframe,
)

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def build_candidate_pipelines(
    numeric_features: list[str], categorical_features: list[str]
) -> dict[str, Pipeline]:
    """Construct baseline regression pipelines sharing leak-free preprocessing."""
    scaled_pre = build_preprocessor(numeric_features, categorical_features, scale_numeric=True)
    poly_pre = build_polynomial_preprocessor(numeric_features, categorical_features, degree=2)

    pipelines: dict[str, Pipeline] = {
        "Linear Regression": Pipeline(
            [("preprocessor", scaled_pre), ("model", LinearRegression())]
        ),
        "Ridge Regression": Pipeline(
            [("preprocessor", scaled_pre), ("model", Ridge(alpha=10.0))]
        ),
        "Polynomial Regression (deg=2 + Ridge)": Pipeline(
            [("preprocessor", poly_pre), ("model", Ridge(alpha=50.0))]
        ),
        "Decision Tree": Pipeline(
            [
                ("preprocessor", scaled_pre),
                ("model", DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", scaled_pre),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=150, max_depth=5, min_samples_leaf=3, random_state=42
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("preprocessor", scaled_pre),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=100,
                        learning_rate=0.05,
                        max_depth=3,
                        min_samples_leaf=4,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("preprocessor", scaled_pre),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=60,
                        learning_rate=0.05,
                        max_depth=4,
                        min_samples_leaf=10,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    if HAS_XGBOOST:
        pipelines["XGBoost"] = Pipeline(
            [
                ("preprocessor", scaled_pre),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=150,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.8,
                        random_state=42,
                    ),
                ),
            ]
        )

    return pipelines


def run_hyperparameter_tuning(
    numeric_features: list[str],
    categorical_features: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Pipeline], dict[str, np.ndarray]]:
    """Run GridSearchCV (Gradient Boosting & Ridge) and RandomizedSearchCV (Random Forest)."""
    scaled_pre = build_preprocessor(numeric_features, categorical_features, scale_numeric=True)
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    tuned_rows: list[dict[str, Any]] = []
    tuned_pipelines: dict[str, Pipeline] = {}
    tuned_preds: dict[str, np.ndarray] = {}

    # 1. GridSearchCV on GradientBoostingRegressor (2*2*2*2 = 16 combinations)
    gbr_pipe = Pipeline(
        [("preprocessor", scaled_pre), ("model", GradientBoostingRegressor(random_state=random_state))]
    )
    gbr_grid = {
        "model__n_estimators": [100, 150],
        "model__learning_rate": [0.04, 0.08],
        "model__max_depth": [2, 3],
        "model__min_samples_leaf": [3, 5],
    }
    gs_gbr = GridSearchCV(gbr_pipe, gbr_grid, cv=cv, scoring="r2", n_jobs=1)
    gs_gbr.fit(X_train, y_train)
    best_gbr = gs_gbr.best_estimator_
    gbr_name = "Tuned Gradient Boosting (GridSearchCV)"
    row_gbr, best_gbr, pred_gbr = evaluate_pipeline(
        gbr_name, best_gbr, X_train, y_train, X_test, y_test, cv_splits, random_state
    )
    row_gbr["Best_Params"] = {
        k.replace("model__", ""): v for k, v in gs_gbr.best_params_.items()
    }
    tuned_rows.append(row_gbr)
    tuned_pipelines[gbr_name] = best_gbr
    tuned_preds[gbr_name] = pred_gbr

    # 2. RandomizedSearchCV on RandomForestRegressor (8 sampled configurations)
    rf_pipe = Pipeline(
        [("preprocessor", scaled_pre), ("model", RandomForestRegressor(random_state=random_state))]
    )
    rf_dist = {
        "model__n_estimators": [150, 200, 250],
        "model__max_depth": [6, 8, 10],
        "model__min_samples_split": [2, 4],
        "model__min_samples_leaf": [1, 2],
        "model__max_features": [0.7, 0.8, 1.0],
    }
    rs_rf = RandomizedSearchCV(
        rf_pipe,
        rf_dist,
        n_iter=8,
        cv=cv,
        scoring="r2",
        random_state=random_state,
        n_jobs=1,
    )
    rs_rf.fit(X_train, y_train)
    best_rf = rs_rf.best_estimator_
    rf_name = "Tuned Random Forest (RandomizedSearchCV)"
    row_rf, best_rf, pred_rf = evaluate_pipeline(
        rf_name, best_rf, X_train, y_train, X_test, y_test, cv_splits, random_state
    )
    row_rf["Best_Params"] = {
        k.replace("model__", ""): v for k, v in rs_rf.best_params_.items()
    }
    tuned_rows.append(row_rf)
    tuned_pipelines[rf_name] = best_rf
    tuned_preds[rf_name] = pred_rf

    return tuned_rows, tuned_pipelines, tuned_preds


def train_and_persist_all(
    test_size: float = 0.2,
    random_state: int = 42,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Execute the full training pipeline, evaluate models, save artifacts and charts."""
    raw_df = load_raw_data(RAW_MATH_CSV)
    clean_df, quality_report = inspect_and_clean_data(raw_df)

    # Prepare engineered dataset (deterministic row-wise features, zero target leakage)
    X, y = prepare_modeling_dataframe(clean_df, include_grade_features=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test
    save_processed_datasets(clean_df, train_df, test_df)

    num_cols, cat_cols = get_feature_groups(X_train)
    mi_df = compute_mutual_info_ranking(X_train, y_train, random_state=random_state)

    # Evaluate baseline models
    pipelines = build_candidate_pipelines(num_cols, cat_cols)
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    preds: dict[str, np.ndarray] = {}

    for name, pipe in pipelines.items():
        row, fitted_pipe, y_pred = evaluate_pipeline(
            name, pipe, X_train, y_train, X_test, y_test, cv_splits=5, random_state=random_state
        )
        rows.append(row)
        fitted[name] = fitted_pipe
        preds[name] = y_pred

    # Tune top ensemble algorithms via GridSearchCV and RandomizedSearchCV
    tuned_rows, tuned_pipes, tuned_preds = run_hyperparameter_tuning(
        num_cols, cat_cols, X_train, y_train, X_test, y_test, cv_splits=5, random_state=random_state
    )
    for row in tuned_rows:
        model_key = row["Model"]
        clean_row = {k: v for k, v in row.items() if k != "Best_Params"}
        rows.append(clean_row)
        fitted[model_key] = tuned_pipes[model_key]
        preds[model_key] = tuned_preds[model_key]

    results_df = (
        pd.DataFrame(rows)
        .sort_values(["CV_R2_Mean", "Test_R2"], ascending=False)
        .reset_index(drop=True)
    )

    best_model_name = str(results_df.iloc[0]["Model"])
    best_pipeline = fitted[best_model_name]
    y_pred_best = preds[best_model_name]

    # Early-warning ablation (without G1 and G2) using Random Forest
    X_ew, y_ew = prepare_modeling_dataframe(clean_df, include_grade_features=False)
    X_ew_tr, X_ew_te, y_ew_tr, y_ew_te = train_test_split(
        X_ew, y_ew, test_size=test_size, random_state=random_state
    )
    ew_num, ew_cat = get_feature_groups(X_ew_tr)
    ew_pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(ew_num, ew_cat, scale_numeric=True)),
            ("model", RandomForestRegressor(n_estimators=250, max_depth=6, random_state=random_state)),
        ]
    )
    ew_row, ew_pipe, _ = evaluate_pipeline(
        "Early-Warning RF (No G1/G2)",
        ew_pipe,
        X_ew_tr,
        y_ew_tr,
        X_ew_te,
        y_ew_te,
        cv_splits=5,
        random_state=random_state,
    )
    early_warning_df = pd.DataFrame(
        [
            {
                "Scenario": "Mid-Term (With G1 & G2)",
                "CV_R2_Mean": float(results_df.iloc[0]["CV_R2_Mean"]),
                "Test_R2": float(results_df.iloc[0]["Test_R2"]),
                "Test_RMSE": float(results_df.iloc[0]["Test_RMSE"]),
                "Test_MAE": float(results_df.iloc[0]["Test_MAE"]),
            },
            {
                "Scenario": "Early-Warning (No G1/G2)",
                "CV_R2_Mean": float(ew_row["CV_R2_Mean"]),
                "Test_R2": float(ew_row["Test_R2"]),
                "Test_RMSE": float(ew_row["Test_RMSE"]),
                "Test_MAE": float(ew_row["Test_MAE"]),
            },
        ]
    )

    # Feature & permutation importance for best model
    perm_df = compute_raw_permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=20, random_state=random_state
    )
    native_imp_df = extract_model_feature_importances(best_pipeline)

    # Persist outputs and artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    results_csv = OUTPUTS_DIR / "model_comparison.csv"
    results_df.to_csv(results_csv, index=False)
    mi_df.to_csv(OUTPUTS_DIR / "mutual_information_train.csv", index=False)
    perm_df.to_csv(OUTPUTS_DIR / "permutation_importance.csv", index=False)

    model_path = MODELS_DIR / "best_student_performance_model.joblib"
    joblib.dump(best_pipeline, model_path)

    # Default profile values (median for numeric, mode for categorical) for UI/inference
    raw_features = [c for c in clean_df.columns if c != TARGET_COL]
    default_values: dict[str, Any] = {}
    categorical_choices: dict[str, list[str]] = {}
    for col in raw_features:
        if pd.api.types.is_numeric_dtype(clean_df[col]):
            default_values[col] = float(clean_df[col].median())
        else:
            default_values[col] = str(clean_df[col].mode()[0])
            categorical_choices[col] = sorted(clean_df[col].unique().tolist())

    metadata = {
        "project": "Student Performance Prediction",
        "dataset": "UCI Student Performance (student-mat.csv)",
        "dataset_doi": "10.24432/C5TG7T",
        "rows_after_cleaning": int(clean_df.shape[0]),
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "raw_features": raw_features,
        "engineered_features": [c for c in X.columns if c not in raw_features],
        "model_input_columns": X.columns.tolist(),
        "target": TARGET_COL,
        "target_scale": [0, 20],
        "best_model_name": best_model_name,
        "best_model_metrics": results_df.iloc[0].to_dict(),
        "tuning_best_params": {
            row["Model"]: row["Best_Params"] for row in tuned_rows
        },
        "early_warning_comparison": early_warning_df.to_dict(orient="records"),
        "default_values": default_values,
        "categorical_choices": categorical_choices,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path = MODELS_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    viz_paths: list[Path] = []
    if save_plots:
        viz_paths.extend(save_eda_visualizations(clean_df, VIZ_DIR))
        viz_paths.extend(
            save_modeling_visualizations(
                results_df=results_df,
                best_model_name=best_model_name,
                y_test=y_test,
                y_pred_best=y_pred_best,
                perm_importance_df=perm_df,
                model_importance_df=native_imp_df,
                early_warning_df=early_warning_df,
                output_dir=VIZ_DIR,
            )
        )

    return {
        "quality_report": quality_report,
        "results_df": results_df,
        "early_warning_df": early_warning_df,
        "best_model_name": best_model_name,
        "model_path": model_path,
        "metadata_path": metadata_path,
        "viz_paths": viz_paths,
        "perm_df": perm_df,
        "mi_df": mi_df,
    }


def main() -> None:
    """CLI entrypoint for training and artifact generation."""
    summary = train_and_persist_all(save_plots=True)
    print("=" * 72)
    print("STUDENT PERFORMANCE PREDICTION — TRAINING SUMMARY")
    print("=" * 72)
    print(f"Dataset shape (clean): {summary['quality_report']['clean_shape']}")
    print(f"Best model selected  : {summary['best_model_name']}")
    print("\nModel Comparison (sorted by 5-fold CV R2):")
    cols = ["Model", "Train_R2", "CV_R2_Mean", "Test_R2", "Test_RMSE", "Test_MAE"]
    print(summary["results_df"][cols].to_string(index=False))
    print("\nEarly-Warning Ablation (Impact of G1 & G2):")
    print(summary["early_warning_df"].to_string(index=False))
    print(f"\nSaved model    : {summary['model_path']}")
    print(f"Saved metadata : {summary['metadata_path']}")
    print(f"Visualizations : {len(summary['viz_paths'])} charts saved to {VIZ_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
