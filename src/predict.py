"""Model loading, batch/single student inference, and human-readable explanations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import MODELS_DIR
from src.preprocessing import add_engineered_features

DEFAULT_MODEL_PATH = MODELS_DIR / "best_student_performance_model.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"


def load_artifacts(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the saved scikit-learn pipeline and accompanying JSON metadata."""
    model = joblib.load(model_path)
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    return model, metadata


def prepare_inference_frame(
    records: pd.DataFrame | list[dict[str, Any]] | dict[str, Any],
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """Normalize input records, fill missing raw columns with defaults, and add features."""
    if isinstance(records, dict):
        df = pd.DataFrame([records])
    elif isinstance(records, list):
        df = pd.DataFrame(records)
    else:
        df = records.copy()

    defaults = metadata["default_values"]
    for col in metadata["raw_features"]:
        if col not in df.columns:
            df[col] = defaults[col]
        else:
            df[col] = df[col].fillna(defaults[col])

    df_featured = add_engineered_features(df, include_grade_features=True)
    return df_featured[metadata["model_input_columns"]]


def predict_student_scores(
    records: pd.DataFrame | list[dict[str, Any]] | dict[str, Any],
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
) -> pd.DataFrame:
    """Predict final Math grade (G3 on 0-20 scale) with risk tier and explanations."""
    model, metadata = load_artifacts(model_path, metadata_path)
    X_input = prepare_inference_frame(records, metadata)
    raw_preds = model.predict(X_input)
    clipped_preds = np.clip(raw_preds, 0.0, 20.0)

    out = X_input.copy()
    out["predicted_G3"] = np.round(clipped_preds, 2)
    out["predicted_pct"] = np.round((clipped_preds / 20.0) * 100.0, 1)
    out["performance_tier"] = [
        classify_performance_tier(score) for score in out["predicted_G3"]
    ]
    out["explanation"] = [
        explain_student_prediction(row, score)
        for (_, row), score in zip(out.iterrows(), out["predicted_G3"])
    ]
    return out


def classify_performance_tier(score: float) -> str:
    """Map Portuguese 0-20 grade scale to interpretable risk/performance tiers."""
    if score < 10.0:
        return "At-Risk (Below Passing < 10/20)"
    if score < 14.0:
        return "Satisfactory (10-13.9/20)"
    if score < 17.0:
        return "Good (14-16.9/20)"
    return "Excellent (17-20/20)"


def explain_student_prediction(row: pd.Series, predicted_g3: float) -> str:
    """Generate a concise, data-grounded explanation for an individual student prediction."""
    reasons: list[str] = []
    g1 = float(row.get("G1", 0))
    g2 = float(row.get("G2", 0))
    trend = g2 - g1
    failures = int(row.get("failures", 0))
    absences = int(row.get("absences", 0))
    studytime = int(row.get("studytime", 2))

    reasons.append(f"Prior grades G1={g1:.0f}, G2={g2:.0f}")
    if trend > 0:
        reasons.append(f"upward trend (+{trend:.0f})")
    elif trend < 0:
        reasons.append(f"downward trend ({trend:.0f})")
    else:
        reasons.append("steady trajectory")

    if failures > 0:
        reasons.append(f"{failures} past failure(s) weigh on score")
    if absences >= 10:
        reasons.append(f"high absences ({absences})")
    elif absences == 0 and g2 < 8:
        reasons.append("low G2 with 0 logged absences flags dropout/no-show risk")

    if studytime >= 3:
        reasons.append("strong weekly study commitment")

    return f"Predicted G3 = {predicted_g3:.1f}/20 (" + "; ".join(reasons) + ")."


def main() -> None:
    """CLI demo scoring realistic unseen student profiles."""
    sample_profiles = [
        {
            "sex": "F",
            "age": 16,
            "studytime": 3,
            "failures": 0,
            "higher": "yes",
            "schoolsup": "no",
            "paid": "yes",
            "absences": 2,
            "G1": 16,
            "G2": 17,
        },
        {
            "sex": "M",
            "age": 17,
            "studytime": 2,
            "failures": 0,
            "higher": "yes",
            "schoolsup": "no",
            "paid": "no",
            "absences": 4,
            "G1": 10,
            "G2": 12,
        },
        {
            "sex": "M",
            "age": 18,
            "studytime": 1,
            "failures": 2,
            "higher": "no",
            "schoolsup": "no",
            "paid": "no",
            "absences": 14,
            "G1": 7,
            "G2": 6,
        },
        {
            "sex": "F",
            "age": 17,
            "studytime": 2,
            "failures": 1,
            "higher": "yes",
            "schoolsup": "yes",
            "paid": "no",
            "absences": 0,
            "G1": 7,
            "G2": 5,
        },
    ]
    preds = predict_student_scores(sample_profiles)
    display_cols = [
        "G1",
        "G2",
        "grade_trend",
        "failures",
        "absences",
        "studytime",
        "predicted_G3",
        "performance_tier",
    ]
    print(preds[display_cols].to_string(index=False))
    print("\nExplanations:")
    for idx, exp in enumerate(preds["explanation"], start=1):
        print(f"  Student {idx}: {exp}")


if __name__ == "__main__":
    main()
