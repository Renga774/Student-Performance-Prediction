"""Data loading, schema documentation, validation, and cleaning utilities."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src import DATA_PROCESSED_DIR, DATA_RAW_DIR

UCI_STUDENT_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
)
RAW_MATH_CSV = DATA_RAW_DIR / "student-mat.csv"
RAW_POR_CSV = DATA_RAW_DIR / "student-por.csv"
CLEAN_MATH_CSV = DATA_PROCESSED_DIR / "student_mat_clean.csv"
TRAIN_CSV = DATA_PROCESSED_DIR / "train.csv"
TEST_CSV = DATA_PROCESSED_DIR / "test.csv"
TARGET_COL = "G3"

# Complete documentation of all 33 attributes in UCI Student Performance (student-mat.csv)
FEATURE_DICTIONARY: dict[str, dict[str, str]] = {
    "school": {"type": "categorical (binary)", "values": "GP, MS", "description": "Student's school (Gabriel Pereira or Mousinho da Silveira)"},
    "sex": {"type": "categorical (binary)", "values": "F, M", "description": "Student's sex (female or male)"},
    "age": {"type": "numeric (int)", "values": "15-22", "description": "Student's age in years"},
    "address": {"type": "categorical (binary)", "values": "U, R", "description": "Home address type (Urban or Rural)"},
    "famsize": {"type": "categorical (binary)", "values": "LE3, GT3", "description": "Family size (<= 3 or > 3)"},
    "Pstatus": {"type": "categorical (binary)", "values": "T, A", "description": "Parent cohabitation status (Living together or Apart)"},
    "Medu": {"type": "numeric (ordinal)", "values": "0-4", "description": "Mother's education (0=none, 1=primary, 2=5th-9th, 3=secondary, 4=higher)"},
    "Fedu": {"type": "numeric (ordinal)", "values": "0-4", "description": "Father's education (0=none, 1=primary, 2=5th-9th, 3=secondary, 4=higher)"},
    "Mjob": {"type": "categorical (nominal)", "values": "teacher, health, services, at_home, other", "description": "Mother's occupation"},
    "Fjob": {"type": "categorical (nominal)", "values": "teacher, health, services, at_home, other", "description": "Father's occupation"},
    "reason": {"type": "categorical (nominal)", "values": "home, reputation, course, other", "description": "Reason to choose this school"},
    "guardian": {"type": "categorical (nominal)", "values": "mother, father, other", "description": "Student's primary guardian"},
    "traveltime": {"type": "numeric (ordinal)", "values": "1-4", "description": "Home-to-school travel time (1=<15m, 2=15-30m, 3=30-60m, 4=>1h)"},
    "studytime": {"type": "numeric (ordinal)", "values": "1-4", "description": "Weekly study time (1=<2h, 2=2-5h, 3=5-10h, 4=>10h)"},
    "failures": {"type": "numeric (int)", "values": "0-3 (4=4+)", "description": "Number of past class failures"},
    "schoolsup": {"type": "categorical (binary)", "values": "yes, no", "description": "Extra educational school support"},
    "famsup": {"type": "categorical (binary)", "values": "yes, no", "description": "Family educational support"},
    "paid": {"type": "categorical (binary)", "values": "yes, no", "description": "Extra paid classes within Mathematics"},
    "activities": {"type": "categorical (binary)", "values": "yes, no", "description": "Extra-curricular activities"},
    "nursery": {"type": "categorical (binary)", "values": "yes, no", "description": "Attended nursery school"},
    "higher": {"type": "categorical (binary)", "values": "yes, no", "description": "Aspires to take higher education"},
    "internet": {"type": "categorical (binary)", "values": "yes, no", "description": "Internet access at home"},
    "romantic": {"type": "categorical (binary)", "values": "yes, no", "description": "Currently in a romantic relationship"},
    "famrel": {"type": "numeric (ordinal)", "values": "1-5", "description": "Quality of family relationships (1=very bad to 5=excellent)"},
    "freetime": {"type": "numeric (ordinal)", "values": "1-5", "description": "Free time after school (1=very low to 5=very high)"},
    "goout": {"type": "numeric (ordinal)", "values": "1-5", "description": "Going out with friends (1=very low to 5=very high)"},
    "Dalc": {"type": "numeric (ordinal)", "values": "1-5", "description": "Workday alcohol consumption (1=very low to 5=very high)"},
    "Walc": {"type": "numeric (ordinal)", "values": "1-5", "description": "Weekend alcohol consumption (1=very low to 5=very high)"},
    "health": {"type": "numeric (ordinal)", "values": "1-5", "description": "Current health status (1=very bad to 5=very good)"},
    "absences": {"type": "numeric (int)", "values": "0-93", "description": "Number of school absences"},
    "G1": {"type": "numeric (int)", "values": "0-20", "description": "First period Math grade"},
    "G2": {"type": "numeric (int)", "values": "0-20", "description": "Second period Math grade"},
    "G3": {"type": "numeric (target)", "values": "0-20", "description": "Final Math grade (target variable)"},
}

EXPECTED_RANGES: dict[str, tuple[int, int]] = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 4),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20),
    "G3": (0, 20),
}


def ensure_uci_dataset(raw_dir: Path = DATA_RAW_DIR) -> Path:
    """Ensure the UCI Student Performance raw CSVs exist locally, downloading if absent."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    math_path = raw_dir / "student-mat.csv"
    if math_path.exists():
        return math_path

    req = urllib.request.Request(UCI_STUDENT_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        outer_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer_zip:
        inner_bytes = outer_zip.read("student.zip")

    (raw_dir / "student.zip").write_bytes(inner_bytes)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zip:
        inner_zip.extractall(raw_dir)
    return math_path


def load_raw_data(path: Path | str = RAW_MATH_CSV) -> pd.DataFrame:
    """Load the raw semicolon-delimited UCI student-mat.csv dataset."""
    csv_path = Path(path)
    if not csv_path.exists():
        ensure_uci_dataset(csv_path.parent)
    return pd.read_csv(csv_path, sep=";")


def inspect_and_clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run data quality checks, normalize strings, validate ranges, and drop duplicates."""
    clean_df = df.copy()

    # Strip accidental whitespace in string/categorical columns
    str_cols = clean_df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in str_cols:
        clean_df[col] = clean_df[col].astype(str).str.strip()

    missing_per_col = clean_df.isnull().sum()
    missing_total = int(missing_per_col.sum())
    duplicate_count = int(clean_df.duplicated().sum())

    if duplicate_count > 0:
        clean_df = clean_df.drop_duplicates().reset_index(drop=True)

    out_of_range: dict[str, int] = {}
    for col, (low, high) in EXPECTED_RANGES.items():
        if col in clean_df.columns:
            invalid = int(((clean_df[col] < low) | (clean_df[col] > high)).sum())
            if invalid > 0:
                out_of_range[col] = invalid
                clean_df[col] = clean_df[col].clip(low, high)

    zero_g3_mask = clean_df[TARGET_COL] == 0
    zero_g3_count = int(zero_g3_mask.sum())
    zero_g3_zero_absences = int((zero_g3_mask & (clean_df["absences"] == 0)).sum())

    report: dict[str, Any] = {
        "raw_shape": df.shape,
        "clean_shape": clean_df.shape,
        "missing_total": missing_total,
        "missing_columns": missing_per_col[missing_per_col > 0].to_dict(),
        "duplicates_removed": duplicate_count,
        "out_of_range_fixed": out_of_range,
        "zero_g3_count": zero_g3_count,
        "zero_g3_zero_absences": zero_g3_zero_absences,
    }
    return clean_df, report


def save_processed_datasets(
    clean_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> None:
    """Persist cleaned dataset and train/test splits for reproducibility."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(processed_dir / "student_mat_clean.csv", index=False)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)
