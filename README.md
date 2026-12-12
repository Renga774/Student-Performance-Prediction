# Student Performance Prediction — End-to-End Machine Learning Project

A complete, production-structured regression project that predicts secondary school students' final Mathematics grade (**`G3`**, scale `0–20`) using the real-world **UCI Student Performance** dataset (`student-mat.csv`).

---
## 🚀 Live Demo

Try the deployed application here:

[Student Performance Prediction – Live App](https://student-performance-prediction-zdszr5pmn as9t2ngclt7jt.streamlit.app)

## Project Upgrade Summary

This repository upgrades an initial prototype notebook (`student_math_score_ml_lifecycle_1.ipynb` / `_2.ipynb`) into a portfolio- and interview-ready ML project:

| Dimension | Original Notebook | Upgraded Project |
| :--- | :--- | :--- |
| **Dataset** | Synthetic 1,000-row CSV (`np.random`) with injected nulls/duplicates and ceiling clipping | Real **UCI Student Performance** (`student-mat.csv`, 395 students, 33 attributes, DOI: `10.24432/C5TG7T`) |
| **Feature Pipeline** | `average_literacy_score` engineered pre-split | Strict post-split `ColumnTransformer` + 4 deterministic row-wise domain features + train-only Mutual Information ranking |
| **Models Compared** | 8 default models on single split (`xgboost` missing in env) | 7 baseline models (including Polynomial deg=2 + Ridge, Gradient Boosting, HistGradientBoosting) + `GridSearchCV` + `RandomizedSearchCV` |
| **Validation** | Single 80/20 split only | **5-Fold Cross-Validation** + Hold-out Test evaluation (`MAE`, `MSE`, `RMSE`, `R²`, Train-Test Overfit Gap) |
| **Diagnostics** | Basic residual histogram & tree importances | Learning curve, permutation importance, error outlier inspection, and **Early-Warning ablation (with vs without `G1`/`G2`)** |
| **Engineering** | Single `.ipynb` file | Modular `src/` package, persisted `.joblib` pipeline + JSON metadata, saved charts, Streamlit `app.py`, `INTERVIEW_PREPARATION.md` |

---

## Project Structure

```text
Student Performance Prediction/
├── data/
│   ├── raw/                        # Original UCI Student Performance archive & CSVs
│   └── processed/                  # Cleaned dataset & persisted train/test splits
├── notebooks/
│   └── student_performance_prediction.ipynb   # Executed end-to-end ML lifecycle notebook
├── models/
│   ├── best_student_performance_model.joblib  # Persisted winning Scikit-learn Pipeline
│   └── model_metadata.json                    # Schema, defaults, metrics & best hyperparameters
├── outputs/
│   ├── model_comparison.csv                   # Cross-validation & test benchmark table
│   ├── mutual_information_train.csv           # Train-only feature signal scores
│   ├── permutation_importance.csv             # Test-set permutation importances
│   └── visualizations/                        # 10 publication-ready EDA & diagnostic plots
├── src/
│   ├── __init__.py                            # Shared project path constants
│   ├── data_loader.py                         # UCI download, schema dict, cleaning & validation
│   ├── preprocessing.py                       # Domain features, ColumnTransformer & MI ranking
│   ├── evaluate.py                            # Metrics, 5-fold CV, permutation importance & plots
│   ├── train.py                               # End-to-end training, tuning & artifact export
│   └── predict.py                             # Model loading, inference & prediction explanations
├── app.py                                     # Interactive Streamlit web application
├── requirements.txt                           # Python dependencies
├── INTERVIEW_PREPARATION.md                   # Complete technical interview prep & 20 Q&As
├── .gitignore
└── README.md
```

---

## Verified Dataset Details

- **Source:** [UCI Machine Learning Repository — Student Performance (ID 320)](https://archive.ics.uci.edu/dataset/320/student+performance) (P. Cortez & A. Silva, 2008).
- **Primary File:** `data/raw/student-mat.csv` (**395 students × 33 features**, semicolon-delimited).
- **Target Variable:** `G3` — final Mathematics grade (`0` to `20`, where `< 10` indicates failing).
- **Why `student-mat.csv` was not concatenated with `student-por.csv`:** Per `data/raw/student.txt`, **382 students appear in both files**. Naively concatenating both datasets would leak identical student profiles across train and test splits.

---

## Key Results (Executed on Real UCI Data)

All models were evaluated with **5-Fold Cross-Validation** on the 316-student training split and tested on the 79-student unseen hold-out split (`random_state=42`):

| Model | Train R² | 5-Fold CV R² | Test R² | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned Random Forest (`RandomizedSearchCV`)** | **0.9798** | **0.8846** | **0.8275** | **1.8809** | **1.1305** |
| Random Forest (Baseline) | 0.9539 | 0.8786 | 0.8146 | 1.9497 | 1.1740 |
| Tuned Gradient Boosting (`GridSearchCV`) | 0.9642 | 0.8709 | 0.8059 | 1.9950 | 1.2049 |
| HistGradientBoosting | 0.9602 | 0.8697 | 0.8092 | 1.9780 | 1.1978 |
| Gradient Boosting (Baseline) | 0.9587 | 0.8683 | 0.8067 | 1.9909 | 1.1818 |
| Polynomial Regression (`deg=2` + Ridge) | 0.8761 | 0.8357 | 0.7625 | 2.2069 | 1.3869 |
| Ridge Regression | 0.8648 | 0.8174 | 0.7390 | 2.3133 | 1.5621 |
| Linear Regression | 0.8656 | 0.8039 | 0.7241 | 2.3784 | 1.6467 |
| Decision Tree | 0.9126 | 0.7973 | 0.6935 | 2.5069 | 1.4583 |

### Early-Warning Ablation (Impact of Prior Grades `G1` & `G2`)

| Scenario | 5-Fold CV R² | Test R² | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: |
| **Mid-Term (With `G1` & `G2`)** | **0.8846** | **0.8275** | **1.8809** | **1.1305** |
| **Early-Warning (No `G1` / `G2`)** | 0.1970 | 0.2690 | 3.8716 | 3.0823 |

---

## Key Analytical Insights

1. **Prior Term Grades Drive Accuracy:** `G2` (`r = 0.905`), `prev_grade_avg`, and `G1` (`r = 0.801`) carry the dominant predictive signal across correlation, Mutual Information, and Test Permutation Importance.
2. **Non-Linear `G3 = 0` Cliff:** All **38 students with `G3 = 0`** in `student-mat.csv` had **`absences = 0`** (even though 25 had `G2 > 0`), reflecting exam no-shows or dropouts. Tree ensembles and degree-2 polynomial features capture this sharp threshold much better than pure linear regression.
3. **Observational Confounding (`schoolsup`):** Students receiving extra school support show lower median `G3` because remedial support is assigned reactively to struggling students—not because tutoring lowers grades.

---

## Visual Highlights

### Model Comparison & Overfitting Check
![Model Comparison](outputs/visualizations/07_model_comparison.png)

### Actual vs Predicted & Residual Diagnostics
![Residuals](outputs/visualizations/08_actual_vs_predicted_and_residuals.png)

### Feature & Permutation Importance
![Feature Importance](outputs/visualizations/09_feature_importance_and_permutation.png)

---

## Quickstart Guide

### 1. Setup Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Training, Tuning & Visualization Pipeline
```bash
python -m src.train
```

### 3. Run Inference Demo on Unseen Students
```bash
python -m src.predict
```

### 4. Open or Re-Run the Jupyter Notebook
```bash
python -m jupyter notebook notebooks/student_performance_prediction.ipynb
```

### 5. Launch the Streamlit Prediction Web App
```bash
python -m streamlit run app.py
```

---

## Documentation
- See [INTERVIEW_PREPARATION.md](INTERVIEW_PREPARATION.md) for a comprehensive technical walkthrough and **20 interview questions & answers** grounded in this implementation.
