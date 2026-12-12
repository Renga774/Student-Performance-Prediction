"""Evaluation metrics, cross-validation diagnostics, permutation importance, and plots."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from src import VIZ_DIR

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 regression metrics."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_pipeline(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, Any], Pipeline, np.ndarray]:
    """Run K-fold CV on training data, fit on full train split, and evaluate on test split."""
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cv_scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "r2": "r2",
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
        },
        n_jobs=1,
    )

    pipeline.fit(X_train, y_train)
    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)

    train_metrics = compute_regression_metrics(y_train, train_pred)
    test_metrics = compute_regression_metrics(y_test, test_pred)

    row = {
        "Model": name,
        "Train_R2": train_metrics["R2"],
        "CV_R2_Mean": float(cv_scores["test_r2"].mean()),
        "CV_R2_Std": float(cv_scores["test_r2"].std()),
        "CV_RMSE_Mean": float(-cv_scores["test_rmse"].mean()),
        "Test_R2": test_metrics["R2"],
        "Test_RMSE": test_metrics["RMSE"],
        "Test_MSE": test_metrics["MSE"],
        "Test_MAE": test_metrics["MAE"],
        "Overfit_Gap_R2": train_metrics["R2"] - test_metrics["R2"],
    }
    return row, pipeline, test_pred


def compute_raw_permutation_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute model-agnostic permutation importance on raw test columns."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="r2",
        n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "feature": X_test.columns.tolist(),
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def extract_model_feature_importances(pipeline: Pipeline) -> pd.DataFrame | None:
    """Extract tree feature_importances_ or linear coefficients mapped to transformed feature names."""
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        return None

    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("poly__", "")
        for name in feature_names
    ]

    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        vals = np.abs(model.coef_)
    else:
        return None

    return (
        pd.DataFrame({"feature": clean_names, "importance": vals})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save_eda_visualizations(
    df: pd.DataFrame, output_dir: Path = VIZ_DIR
) -> list[Path]:
    """Generate and save all Phase 3 EDA visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Histograms of G1, G2, G3, and absences
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    hist_specs = [
        ("G3", "Final Math Grade (G3) Distribution", "#2E6F95"),
        ("G2", "Second Period Grade (G2) Distribution", "#457B9D"),
        ("G1", "First Period Grade (G1) Distribution", "#52B788"),
        ("absences", "School Absences Distribution", "#E07A5F"),
    ]
    for ax, (col, title, color) in zip(axes.ravel(), hist_specs):
        sns.histplot(df[col], kde=True, bins=20, ax=ax, color=color, edgecolor="white")
        mean_val = df[col].mean()
        med_val = df[col].median()
        ax.axvline(mean_val, color="#D62828", linestyle="--", lw=1.8, label=f"Mean: {mean_val:.2f}")
        ax.axvline(med_val, color="#1D3557", linestyle=":", lw=1.8, label=f"Median: {med_val:.1f}")
        ax.set_title(title, fontweight="bold")
        ax.legend()
    plt.tight_layout()
    p1 = output_dir / "01_target_and_score_distributions.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Bar charts across key categorical/ordinal patterns
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    bar_specs = [
        ("failures", "Mean Final Grade (G3) by Past Failures"),
        ("studytime", "Mean Final Grade (G3) by Weekly Study Time"),
        ("Medu", "Mean Final Grade (G3) by Mother's Education"),
        ("higher", "Mean Final Grade (G3) by Higher Education Goal"),
    ]
    for ax, (col, title) in zip(axes.ravel(), bar_specs):
        plot_col = df[col].astype(str)
        order = sorted(plot_col.unique())
        sns.barplot(
            x=plot_col,
            y=df["G3"],
            hue=plot_col,
            order=order,
            palette="viridis",
            errorbar="se",
            legend=False,
            ax=ax,
        )
        ax.set_xlabel(col)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Mean G3 (0-20)")
    plt.tight_layout()
    p2 = output_dir / "02_categorical_and_behavioral_analysis.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Box plots and outlier analysis
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.boxplot(data=df, x="failures", y="G3", hue="failures", palette="Set2", legend=False, ax=axes[0, 0])
    axes[0, 0].set_title("G3 Distribution by Past Failures", fontweight="bold")
    sns.boxplot(data=df, x="schoolsup", y="G3", hue="schoolsup", palette="Set2", legend=False, ax=axes[0, 1])
    axes[0, 1].set_title("G3 Distribution by Extra School Support", fontweight="bold")
    sns.boxplot(data=df, x="internet", y="G3", hue="internet", palette="Set2", legend=False, ax=axes[1, 0])
    axes[1, 0].set_title("G3 Distribution by Home Internet Access", fontweight="bold")
    sns.boxplot(data=df, y="absences", color="#E07A5F", ax=axes[1, 1])
    axes[1, 1].set_title("Absences Outlier Detection (IQR)", fontweight="bold")
    plt.tight_layout()
    p3 = output_dir / "03_boxplots_and_outliers.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Scatter plots (G2 vs G3 and G1 vs G3) highlighting zero-G3 dropout cluster
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    plot_df = df.copy()
    plot_df["Status"] = np.where(plot_df["G3"] == 0, "G3 = 0 (No-Show / Fail)", "G3 > 0 (Completed)")
    sns.scatterplot(
        data=plot_df, x="G2", y="G3", hue="Status", style="Status", alpha=0.8, s=55, ax=axes[0]
    )
    axes[0].plot([0, 20], [0, 20], "k--", alpha=0.5, label="y = x")
    axes[0].set_title("G2 vs Final Math Grade (G3)", fontweight="bold")
    sns.scatterplot(
        data=plot_df, x="G1", y="G3", hue="Status", style="Status", alpha=0.8, s=55, ax=axes[1]
    )
    axes[1].plot([0, 20], [0, 20], "k--", alpha=0.5, label="y = x")
    axes[1].set_title("G1 vs Final Math Grade (G3)", fontweight="bold")
    plt.tight_layout()
    p4 = output_dir / "04_grade_trajectory_scatter.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Correlation heatmap of numeric attributes
    num_cols = [
        "G3", "G2", "G1", "failures", "Medu", "Fedu",
        "studytime", "goout", "Dalc", "Walc", "absences", "age",
    ]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Pearson Correlation Heatmap (Key Numeric Attributes)", fontweight="bold")
    plt.tight_layout()
    p5 = output_dir / "05_correlation_heatmap.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Pair plot of core quantitative features
    pair_df = df[["G1", "G2", "G3", "absences", "failures"]].copy()
    pair_df["has_failures"] = np.where(pair_df["failures"] > 0, "Past Failures >= 1", "0 Failures")
    pair_grid = sns.pairplot(
        pair_df[["G1", "G2", "G3", "absences", "has_failures"]],
        hue="has_failures",
        diag_kind="kde",
        plot_kws={"alpha": 0.65, "s": 35},
    )
    pair_grid.fig.suptitle("Pair Plot: Grades & Absences by Past Failure History", y=1.02, fontweight="bold")
    p6 = output_dir / "06_pairplot_key_features.png"
    pair_grid.savefig(p6, bbox_inches="tight")
    plt.close(pair_grid.fig)
    saved_paths.append(p6)

    return saved_paths


def save_modeling_visualizations(
    results_df: pd.DataFrame,
    best_model_name: str,
    y_test: pd.Series,
    y_pred_best: np.ndarray,
    perm_importance_df: pd.DataFrame,
    model_importance_df: pd.DataFrame | None,
    early_warning_df: pd.DataFrame | None = None,
    output_dir: Path = VIZ_DIR,
) -> list[Path]:
    """Generate and save Phase 10 model comparison, residual, and feature importance charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 7. Model comparison (CV R2, Test R2, Test RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    melted = results_df.melt(
        id_vars="Model",
        value_vars=["CV_R2_Mean", "Test_R2"],
        var_name="Split",
        value_name="R2",
    )
    sns.barplot(data=melted, x="R2", y="Model", hue="Split", palette="Set2", ax=axes[0])
    axes[0].set_title("Model Comparison — 5-Fold CV R² vs Test R²", fontweight="bold", pad=28)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True)
    axes[0].set_xlim(0, 1.0)

    sns.barplot(
        data=results_df.sort_values("Test_RMSE"),
        x="Test_RMSE",
        y="Model",
        hue="Model",
        palette="viridis",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Model Comparison — Test RMSE (lower is better)", fontweight="bold")
    plt.tight_layout()
    p7 = output_dir / "07_model_comparison.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p7)

    # 8. Actual vs Predicted & Residual diagnostics
    residuals = np.asarray(y_test) - np.asarray(y_pred_best)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    axes[0].scatter(y_test, y_pred_best, alpha=0.75, color="#2E6F95", edgecolors="white")
    axes[0].plot([0, 20], [0, 20], "r--", lw=2, label="Perfect Prediction")
    axes[0].set_xlabel("Actual Math Grade (G3)")
    axes[0].set_ylabel("Predicted Math Grade (G3)")
    axes[0].set_title(f"Actual vs Predicted ({best_model_name})", fontweight="bold")
    axes[0].legend()

    axes[1].scatter(y_pred_best, residuals, alpha=0.75, color="#457B9D", edgecolors="white")
    axes[1].axhline(0, color="#D62828", linestyle="--", lw=1.8)
    axes[1].set_xlabel("Predicted Math Grade (G3)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].set_title("Residuals vs Predicted Values", fontweight="bold")

    sns.histplot(residuals, kde=True, bins=18, ax=axes[2], color="#E07A5F")
    axes[2].axvline(0, color="#1D3557", linestyle="--", lw=1.8)
    axes[2].set_xlabel("Residual (Actual - Predicted)")
    axes[2].set_title("Prediction Error Distribution", fontweight="bold")

    plt.tight_layout()
    p8 = output_dir / "08_actual_vs_predicted_and_residuals.png"
    fig.savefig(p8, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p8)

    # 9. Feature importance (Permutation & Model-native)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    top_perm = perm_importance_df.head(12)
    sns.barplot(
        data=top_perm,
        x="importance_mean",
        y="feature",
        hue="feature",
        palette="mako",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title(f"Top 12 Permutation Importances (Test R² Drop)", fontweight="bold")
    axes[0].set_xlabel("Mean Decrease in R²")

    if model_importance_df is not None and not model_importance_df.empty:
        top_mod = model_importance_df.head(12)
        sns.barplot(
            data=top_mod,
            x="importance",
            y="feature",
            hue="feature",
            palette="rocket",
            legend=False,
            ax=axes[1],
        )
        axes[1].set_title(f"Top 12 Native Importances ({best_model_name})", fontweight="bold")
        axes[1].set_xlabel("Importance Score")
    else:
        axes[1].axis("off")

    plt.tight_layout()
    p9 = output_dir / "09_feature_importance_and_permutation.png"
    fig.savefig(p9, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p9)

    # 10. Early-Warning vs Mid-Year Comparison & Overfitting Gap
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    overfit_df = results_df.melt(
        id_vars="Model",
        value_vars=["Train_R2", "CV_R2_Mean", "Test_R2"],
        var_name="Evaluation",
        value_name="R2",
    )
    sns.barplot(data=overfit_df, x="R2", y="Model", hue="Evaluation", palette="muted", ax=axes[0])
    axes[0].set_title("Overfitting Check: Train vs CV vs Test R²", fontweight="bold", pad=28)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=True)
    axes[0].set_xlim(0, 1.05)

    if early_warning_df is not None and not early_warning_df.empty:
        ew_plot = early_warning_df.copy()
        sns.barplot(
            data=ew_plot,
            x="Test_R2",
            y="Scenario",
            hue="Scenario",
            palette="coolwarm",
            legend=False,
            ax=axes[1],
        )
        axes[1].set_title("Impact of Prior Grades (Mid-Term vs Early-Warning)", fontweight="bold")
        axes[1].set_xlim(0, 1.0)
    else:
        axes[1].axis("off")

    plt.tight_layout()
    p10 = output_dir / "10_overfitting_and_early_warning.png"
    fig.savefig(p10, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p10)

    return saved_paths
