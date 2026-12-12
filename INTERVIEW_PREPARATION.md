# Technical Interview Preparation — Student Performance Prediction

This guide prepares you to present and defend every modeling, engineering, and analytical decision in the **Student Performance Prediction** project during Data Science and Machine Learning interviews.

---

## 1. 60-Second Project Pitch (Elevator Explanation)

> *"I built an end-to-end regression pipeline on the real-world UCI Student Performance dataset (`student-mat.csv`, 395 secondary-school students across 33 attributes) to forecast final Math grades (`G3`, 0–20 scale) and identify at-risk students early. After upgrading an initial synthetic-data prototype, I engineered leak-free domain features (`prev_grade_avg`, `grade_trend`, `parent_edu_avg`, `total_alc`), encapsulated imputation, scaling, and encoding inside Scikit-learn `ColumnTransformer` pipelines, and benchmarked linear, polynomial, tree, and boosting models using 5-fold cross-validation. A Random Forest tuned via `RandomizedSearchCV` achieved the highest generalization performance (`5-Fold CV R² = 0.8846`, `Test R² = 0.8275`, `MAE = 1.13` points out of 20). I also conducted an early-warning ablation removing `G1` and `G2` to demonstrate temporal feature dependency, exported the pipeline via `joblib`, and deployed a Streamlit prediction interface."*

---

## 2. Problem Statement & Business Framing

- **Problem:** Schools need to detect academically at-risk Mathematics students before final exams so counselors and teachers can intervene with tutoring, study planning, or attendance support.
- **ML Task:** Supervised **Regression** predicting continuous final Math score `G3` (`0–20` scale; `< 10` is failing in Portugal).
- **Why Regression Instead of Classification?**
  1. Predicting the exact numeric grade preserves **granularity** (knowing whether a student is at `9.5/20` vs `3.0/20` matters for triage).
  2. Risk tiers (`At-Risk < 10`, `Satisfactory 10–13.9`, `Good 14–16.9`, `Excellent 17–20`) can still be derived deterministically post-prediction in `src/predict.py` without throwing away continuous information during training.
  3. Residual errors directly measure closeness to passing thresholds in human-interpretable grade points.

---

## 3. Dataset Explanation & Data Integrity Decisions

- **Dataset:** UCI Student Performance (`student-mat.csv`), collected from two Portuguese schools (*Gabriel Pereira* and *Mousinho da Silveira*) by Cortez & Silva (2008).
- **Why replace the original synthetic `students.csv`?** The original notebook generated scores via `np.random.normal` and clipped `math_score` at `100` (creating an artificial ceiling where >25% of rows hit `100.0`). Replacing it with real UCI records tests models on authentic human behavior, skew, confounding, and edge cases.
- **Why keep `student-mat.csv` (395 rows) separate from `student-por.csv` (649 rows)?** Per `data/raw/student.txt`, **382 students overlap between both files**. Naively concatenating them would place the same student in both training and test splits, inflating metrics through student identity leakage.
- **Key Data Discovery (`G3 == 0`):** All **38 students with `G3 = 0`** also had **`absences = 0`**, even though **25 of them had `G2 > 0`**. Rather than deleting these rows as outliers, we retained them because they represent real exam no-shows/dropouts.

---

## 4. Algorithms Compared & How They Work

1. **Linear Regression (OLS):** Fits $\hat{y} = w^T x + b$ minimizing squared residuals. Fast, interpretable baseline, but cannot model non-linear drops (`G3 = 0` cliff) and suffers variance from collinear predictors (`G1`, `G2`, `prev_grade_avg`).
2. **Ridge Regression ($L_2$ Regularization):** Minimizes $\sum (y_i - \hat{y}_i)^2 + \alpha \|w\|_2^2$ ($\alpha=10$). Shrinks correlated coefficients evenly, lifting Test $R^2$ from `0.7241` (OLS) to `0.7390`.
3. **Polynomial Regression (`degree=2` + Ridge):** Applies degree-2 quadratic and pairwise interaction terms *only* to 6 key numeric features (`G1`, `G2`, `prev_grade_avg`, `grade_trend`, `absences`, `failures`) before Ridge ($\alpha=50$). Captures curved relationships without exploding one-hot categorical interactions, boosting Test $R^2$ to `0.7625` (CV $R^2 = 0.8357$).
4. **Decision Tree Regressor (`max_depth=4`):** Learns interpretable axis-aligned threshold rules. Overfits most on this 316-row training split (`Train R² = 0.9126`, `Test R² = 0.6935`, gap `0.2191`).
5. **Random Forest Regressor:** Trains an ensemble of decorrelated decision trees on bootstrap samples with random feature subsampling (`max_features`). Averaging trees dramatically slashes variance while modeling the non-linear `G2`/`absences` dropout threshold.
6. **Gradient Boosting Regressor:** Builds shallow trees sequentially where each tree fits the negative gradient (pseudo-residuals) of the previous ensemble. Tuned via `GridSearchCV`.
7. **HistGradientBoosting Regressor:** Bins continuous values into integer histograms (LightGBM-style) for fast split finding; natively handles missing values and non-linearities. *(Plus optional `XGBoost` auto-detection if installed.)*

---

## 5. Feature Engineering & Leakage Prevention

- **Engineered Features (`src/preprocessing.py`):**
  - `prev_grade_avg = (G1 + G2) / 2` — overall prior academic standing.
  - `grade_trend = G2 - G1` — positive or negative mid-year trajectory.
  - `parent_edu_avg = (Medu + Fedu) / 2` — combined household educational background.
  - `total_alc = Dalc + Walc` — cumulative alcohol index.
- **Leakage Guards:**
  1. All engineered features are strictly **row-wise** and never touch `G3` or cross-row aggregates.
  2. `train_test_split` runs **before** fitting `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and `mutual_info_regression`.
  3. All transformations live inside a Scikit-learn `ColumnTransformer` + `Pipeline`, guaranteeing identical preprocessing at training, CV, and Streamlit inference time.
- **Feature Selection Findings:** Mutual Information on `X_train` showed `G2` (`1.38`), `prev_grade_avg` (`1.22`), `G1` (`0.79`), `absences` (`0.13`), and `grade_trend` (`0.12`) dominate signal, while features like `famsize`, `reason`, `guardian`, `activities`, and `famsup` scored `0.000`. Checking 5-fold CV *without peeking at the test set* confirmed retaining all features gave slightly higher CV $R^2$ (`0.8786` vs `0.8739` pruned), so all features were preserved inside the pipeline.

---

## 6. Evaluation Metrics & Final Model Selection

| Metric | Formula Intuition | Tuned Random Forest Result | Plain-English Meaning |
| :--- | :--- | :---: | :--- |
| **MAE** | Mean of $\|y - \hat{y}\|$ | **`1.1305`** | Predictions are off by ~1.13 points on a 0–20 scale on average |
| **MSE** | Mean of $(y - \hat{y})^2$ | **`3.5379`** | Heavily penalizes large misses (like `G3 = 0` no-shows) |
| **RMSE** | $\sqrt{\text{MSE}}$ | **`1.8809`** | Typical error magnitude in 0–20 grade units, sensitive to outliers |
| **R²** | $1 - \frac{\text{SSE}}{\text{SST}}$ | **`0.8275`** (Test) / **`0.8846`** (CV) | Explains ~83%–88% of final Math grade variance |

**Why Tuned Random Forest (`RandomizedSearchCV`) Won:**
- Ranked **#1 on 5-Fold CV $R^2$ (`0.8846`)**, **#1 on Test $R^2$ (`0.8275`)**, **#1 on Test RMSE (`1.8809`)**, and **#1 on Test MAE (`1.1305`)**.
- Best hyperparameters found: `n_estimators=250`, `max_depth=10`, `min_samples_split=4`, `min_samples_leaf=1`, `max_features=0.7`.

---

## 7. Challenges Faced, Limitations & Future Improvements

### Challenges Faced
1. **Synthetic vs Real Data Discrepancy:** The original notebook's synthetic data had artificial `100.0` ceiling clipping; migrating to real UCI records exposed real skew (`absences` up to `75`) and `G3 = 0` dropouts.
2. **Bimodal `G3 = 0` Outliers:** Residual plots showed the few errors > 5 points occurred when students with `G2 = 6–9` and `absences = 0` scored `0` on `G3`.
3. **Temporal Feature Dependency:** Removing `G1` and `G2` drops Test $R^2$ from `0.8275` to `0.2690`, proving socio-demographic features alone cannot pinpoint exact grades.
4. **Windows Execution Reliability:** Multiprocessing (`n_jobs=-1`) inside nested CV/Streamlit and interactive Matplotlib backends can stall on Windows; switching to `n_jobs=1` and non-interactive `Agg` rendering in `src/evaluate.py` made training deterministic.

### Limitations
- **Small Sample Size (`N = 395`):** Only 79 test rows; single-split test metrics fluctuate slightly more than 5-fold CV estimates.
- **Geographic & Temporal Scope:** Collected from two Portuguese schools (~2005–2006) on a 0–20 grading scale; retraining is needed before generalizing to other countries or curricula.
- **Mid-Term Dependency:** High accuracy (`R² = 0.83`) assumes `G1` and `G2` exist; before term 1 grades are issued, only coarse risk triage is possible.

### Future Improvements
1. **Dedicated Early-Warning Classifier:** Pair the mid-term regressor with a calibrated binary classifier (`G3 < 10`) trained on start-of-year features plus attendance logs.
2. **SHAP Per-Student Explanations:** Integrate TreeSHAP force/waterfall plots into `app.py` to quantify exact point contributions per student.
3. **Conformal Prediction Intervals:** Output 90% confidence ranges (e.g., `12.5 ± 2.3`) instead of point estimates alone.
4. **Automated Monitoring & CI:** Add `pytest` unit tests for `src/preprocessing.py` and data drift checks before termly retraining.

---

## 8. Top 20 Technical Interview Questions & Answers

1. **Q: Why did you replace the original notebook's dataset?**  
   *A:* The original notebook generated `students.csv` using `np.random`, causing ~25% of `math_score` rows to clip at `100.0` and contradicting realistic school dynamics. I replaced it with the real UCI Student Performance Math dataset (`student-mat.csv`, 395 students, 33 attributes) to benchmark on genuine student outcomes.

2. **Q: Why didn't you merge `student-mat.csv` and `student-por.csv` to get 1,044 rows?**  
   *A:* According to `data/raw/student.txt`, 382 students took both courses. Concatenating both CSVs would put the same student in both training and test splits—causing **group/entity data leakage**.

3. **Q: What is the biggest data quirk in `student-mat.csv`, and how did you handle it?**  
   *A:* 38 students (9.6%) have `G3 == 0`, and all 38 also have `absences == 0`—even though 25 of them had positive `G2` grades. They represent real exam no-shows/dropouts, not typos, so we kept them and relied on non-linear tree ensembles to learn the boundary.

4. **Q: Explain why `schoolsup = yes` correlates with *lower* Math grades in EDA.**  
   *A:* That is **confounding by indication (selection bias)**. Schools assign remedial tutoring (`schoolsup`) to students already struggling, so comparing raw group medians makes support look harmful when it is actually a marker of pre-existing risk.

5. **Q: How did you prevent data leakage in your pipeline?**  
   *A:* (1) Performed the 80/20 `train_test_split` *before* fitting any `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, or `mutual_info_regression` selector. (2) Kept all engineered features strictly row-wise without `G3`. (3) Wrapped preprocessing inside Scikit-learn `Pipeline` / `ColumnTransformer`.

6. **Q: Why does your `ColumnTransformer` still include `SimpleImputer` if `student-mat.csv` has zero missing values?**  
   *A:* Production defensiveness. Real school SIS exports or interactive inputs often contain missing fields; keeping `median` (numeric) and `most_frequent` (categorical) imputers inside the persisted `.joblib` pipeline prevents inference crashes.

7. **Q: Why did you apply `PolynomialFeatures(degree=2)` only to 6 numeric features instead of the entire preprocessed matrix?**  
   *A:* Applying degree-2 polynomials after `OneHotEncoder` creates hundreds of sparse, collinear dummy interaction terms that severely overfit a 316-row training set. Restricting `PolynomialFeatures` to 6 core continuous features (`G1`, `G2`, `prev_grade_avg`, `grade_trend`, `absences`, `failures`) + Ridge ($\alpha=50$) improved CV $R^2$ from `0.8174` to `0.8357`.

8. **Q: Why did `Random Forest` and `Gradient Boosting` beat `Linear Regression` by ~10 percentage points in $R^2$?**  
   *A:* Linear regression assumes a global straight hyperplane, so the sharp `G3 = 0` dropoff for low-`G2` / `absences = 0` students introduces systematic linear error. Tree ensembles partition space non-linearly to isolate both the smooth `G2 -> G3` trend and the `G3 = 0` region.

9. **Q: Why did you evaluate using 5-fold CV *in addition* to an 80/20 hold-out split?**  
   *A:* With 395 rows, a single 79-row test split can have high sampling variance depending on how many `G3 = 0` students fall into test. Averaging across 5 folds (`CV R² = 0.8846 ± 0.0352`) gives a much stabler model-selection signal before verifying on the untouched test split.

10. **Q: Why did you use `OneHotEncoder(drop="if_binary", handle_unknown="ignore")`?**  
    *A:* `drop="if_binary"` collapses binary features (`sex`, `higher`, `internet`, etc.) into a single column avoiding redundant collinearity in linear models, while keeping full one-hot columns for multi-category nominal features (`Mjob`, `Fjob`, `reason`) so `handle_unknown="ignore"` never crashes on unseen test categories.

11. **Q: What is the difference between `GridSearchCV` and `RandomizedSearchCV`, and how did you use both?**  
    *A:* `GridSearchCV` exhaustively evaluates every combination on a discrete Cartesian grid—ideal for smaller spaces like our 16-config Gradient Boosting grid. `RandomizedSearchCV` samples fixed-budget candidates from larger parameter distributions (used across 5 hyperparameters of Random Forest), finding a winning model (`Test R² = 0.8275`) much faster.

12. **Q: Look at `Train R² = 0.9798` vs `Test R² = 0.8275` for Tuned Random Forest—is that overfitting?**  
    *A:* Moderate variance gap (`0.152`), common with `min_samples_leaf=1` trees on small `N=316` data. Importantly, its **5-fold CV $R^2$ (`0.8846`) and Test $R^2$ (`0.8275`) both beat more constrained shallow trees** (`Decision Tree max_depth=4` had `Test R² = 0.6935`), proving the ensemble generalizes better overall.

13. **Q: What is the difference between Random Forest's `feature_importances_` and `permutation_importance`?**  
    *A:* Impurity-based `feature_importances_` is computed on the training set and is biased toward high-cardinality or correlated numeric features (e.g., `reason_home` crept into top 4 native importances). Test-set `permutation_importance` shuffles one raw column at a time on unseen data and measures actual $R^2$ drop—exposing that `G2`, `prev_grade_avg`, and `absences` truly drive generalization while `reason` actually adds slight noise (`-0.024`).

14. **Q: Why did you NOT drop the low-MI features (`reason`, `nursery`, `Pstatus`, `guardian`, `famsize`) from the final pipeline?**  
    *A:* When tested strictly via 5-fold CV on the training split (without peeking at the test set), keeping all 36 features scored higher CV $R^2$ (`0.8786` baseline / `0.8846` tuned) than pruning them (`0.8689`). Selecting features by peeking at `Test R²` would be test-set leakage.

15. **Q: Why is `RMSE` (`1.88`) noticeably larger than `MAE` (`1.13`) on your best model?**  
    *A:* Because RMSE squares errors before averaging, making it sensitive to the few large `6–8` point errors on ambiguous `G3 = 0` boundary cases, whereas MAE weights every student linearly and reflects typical accuracy (`~1.13` points) for normal students.

16. **Q: How did your Early-Warning ablation work, and what does it teach stakeholders?**  
    *A:* We retrained Random Forest after dropping `G1`, `G2`, `prev_grade_avg`, and `grade_trend`. Test $R^2$ fell from `0.8275` to `0.2690` (`RMSE` doubled from `1.88` to `3.87`). That proves to administrators that accurate grade forecasting requires at least Period 1 (`G1`) grades, while start-of-year models should only be used for coarse risk flags (`failures`, `higher`).

17. **Q: Why did you save the full Scikit-learn `Pipeline` with `joblib` instead of saving just the `RandomForestRegressor`?**  
    *A:* Saving the full `Pipeline` (`ColumnTransformer` + `RandomForestRegressor`) guarantees the exact training-time imputation medians, scaler means/variances, and one-hot column order are coupled with the estimator—preventing train-serving skew in `src/predict.py` and `app.py`.

18. **Q: Why did you avoid putting a custom Python class inside the pickled `.joblib` file?**  
    *A:* Pickling custom classes ties `.joblib` loading to specific module paths (`__main__` vs `src.preprocessing`). Keeping deterministic row-wise feature engineering in `add_engineered_features()` and only standard Scikit-learn objects inside the `.joblib` makes the serialized model portable across scripts.

19. **Q: What happens if a new school submits a student with `school="XYZ"` or a missing `studytime` to your Streamlit app?**  
    *A:* Missing numeric/categorical fields are imputed using training medians/modes (and UI defaults in `model_metadata.json`), while unseen categorical values like `"XYZ"` are safely encoded as all-zeros by `OneHotEncoder(handle_unknown="ignore")` without throwing an exception.

20. **Q: How would you improve this model if a school district deployed it next semester?**  
    *A:* (1) Collect weekly attendance/quiz signals prior to `G1` so early-warning accuracy improves; (2) perform time-based cross-validation across cohorts (train on 2025 cohort, test on 2026 cohort) rather than random splits; (3) add TreeSHAP per-student explanations and monitor target/covariate drift each term.
