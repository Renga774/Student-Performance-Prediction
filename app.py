"""Streamlit web interface for the Student Performance Prediction project."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import MODELS_DIR, OUTPUTS_DIR, VIZ_DIR
from src.predict import load_artifacts, predict_student_scores

st.set_page_config(
    page_title="Student Math Performance Predictor",
    page_icon="🎓",
    layout="wide",
)

MODEL_PATH = MODELS_DIR / "best_student_performance_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
COMPARISON_CSV = OUTPUTS_DIR / "model_comparison.csv"


@st.cache_resource
def get_model_bundle():
    """Load persisted pipeline and metadata once per server session."""
    return load_artifacts(MODEL_PATH, METADATA_PATH)


@st.cache_data
def get_model_leaderboard() -> pd.DataFrame | None:
    """Load saved cross-validation and test comparison table."""
    if COMPARISON_CSV.exists():
        return pd.read_csv(COMPARISON_CSV)
    return None


def main() -> None:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Trained model artifacts not found. Run `python -m src.train` first."
        )
        return

    _, metadata = get_model_bundle()
    best_metrics = metadata["best_model_metrics"]
    defaults = metadata["default_values"]

    st.title("🎓 Student Math Performance Predictor")
    st.caption(
        "Built on the real-world UCI Student Performance dataset "
        f"(`student-mat.csv`, N={metadata['rows_after_cleaning']}) • "
        f"Active model: **{metadata['best_model_name']}**"
    )

    with st.sidebar:
        st.header("Model Snapshot")
        st.metric("5-Fold CV R²", f"{best_metrics['CV_R2_Mean']:.4f}")
        st.metric("Hold-out Test R²", f"{best_metrics['Test_R2']:.4f}")
        st.metric("Test RMSE (0–20)", f"{best_metrics['Test_RMSE']:.2f}")
        st.metric("Test MAE (0–20)", f"{best_metrics['Test_MAE']:.2f}")
        st.markdown("---")
        st.markdown(
            "**Grading Scale (Portugal 0–20):**\n"
            "- `17–20`: Excellent\n"
            "- `14–16.9`: Good\n"
            "- `10–13.9`: Satisfactory (Passing)\n"
            "- `< 10`: At-Risk (Below Passing)"
        )

    st.subheader("Enter Student Academic & Background Profile")
    with st.form("student_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### 1. Academic Record")
            g1 = st.slider("First Period Math Grade (G1)", 0, 20, int(defaults["G1"]))
            g2 = st.slider("Second Period Math Grade (G2)", 0, 20, int(defaults["G2"]))
            failures = st.selectbox(
                "Past Class Failures", [0, 1, 2, 3], index=int(defaults["failures"])
            )
            absences = st.number_input(
                "School Absences", min_value=0, max_value=93, value=int(defaults["absences"])
            )

        with col2:
            st.markdown("#### 2. Study Habits & Support")
            studytime_map = {
                1: "1 — < 2 hours/week",
                2: "2 — 2 to 5 hours/week",
                3: "3 — 5 to 10 hours/week",
                4: "4 — > 10 hours/week",
            }
            studytime = st.selectbox(
                "Weekly Study Time",
                options=list(studytime_map.keys()),
                format_func=lambda k: studytime_map[k],
                index=1,
            )
            higher = st.selectbox("Wants Higher Education", ["yes", "no"], index=0)
            schoolsup = st.selectbox("Extra School Support", ["no", "yes"], index=0)
            paid = st.selectbox("Extra Paid Math Classes", ["no", "yes"], index=0)
            internet = st.selectbox("Home Internet Access", ["yes", "no"], index=0)

        with col3:
            st.markdown("#### 3. Student & Lifestyle")
            sex = st.selectbox("Sex", ["F", "M"], index=0)
            age = st.slider("Age", 15, 22, int(defaults["age"]))
            medu = st.slider("Mother's Education (0=none, 4=higher)", 0, 4, int(defaults["Medu"]))
            fedu = st.slider("Father's Education (0=none, 4=higher)", 0, 4, int(defaults["Fedu"]))
            goout = st.slider("Going Out with Friends (1=low, 5=high)", 1, 5, int(defaults["goout"]))
            walc = st.slider("Weekend Alcohol Consumption (1=low, 5=high)", 1, 5, int(defaults["Walc"]))

        with st.expander("Optional Additional Context (Defaults Pre-Filled)"):
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                school = st.selectbox("School", ["GP", "MS"], index=0)
                address = st.selectbox("Home Address", ["U", "R"], index=0)
                famsize = st.selectbox("Family Size", ["GT3", "LE3"], index=0)
                pstatus = st.selectbox("Parents Together", ["T", "A"], index=0)
            with ec2:
                mjob = st.selectbox(
                    "Mother's Job",
                    ["other", "services", "at_home", "teacher", "health"],
                    index=0,
                )
                fjob = st.selectbox(
                    "Father's Job",
                    ["other", "services", "teacher", "at_home", "health"],
                    index=0,
                )
                reason = st.selectbox(
                    "School Choice Reason",
                    ["course", "home", "reputation", "other"],
                    index=0,
                )
                guardian = st.selectbox("Primary Guardian", ["mother", "father", "other"], index=0)
            with ec3:
                traveltime = st.slider("Travel Time (1=<15m, 4=>1h)", 1, 4, int(defaults["traveltime"]))
                famsup = st.selectbox("Family Educational Support", ["yes", "no"], index=0)
                activities = st.selectbox("Extracurricular Activities", ["yes", "no"], index=0)
                romantic = st.selectbox("In Romantic Relationship", ["no", "yes"], index=0)
                dalc = st.slider("Workday Alcohol (1=low, 5=high)", 1, 5, int(defaults["Dalc"]))
                health = st.slider("Health Status (1=poor, 5=good)", 1, 5, int(defaults["health"]))

        submitted = st.form_submit_button("Predict Final Math Score (G3)", type="primary")

    if submitted:
        student_payload = {
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": pstatus,
            "Medu": medu,
            "Fedu": fedu,
            "Mjob": mjob,
            "Fjob": fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": defaults["nursery"],
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": defaults["famrel"],
            "freetime": defaults["freetime"],
            "goout": goout,
            "Dalc": dalc,
            "Walc": walc,
            "health": health,
            "absences": absences,
            "G1": g1,
            "G2": g2,
        }
        result_df = predict_student_scores(student_payload, MODEL_PATH, METADATA_PATH)
        row = result_df.iloc[0]
        pred_g3 = float(row["predicted_G3"])
        pred_pct = float(row["predicted_pct"])
        tier = str(row["performance_tier"])
        trend = float(row["grade_trend"])

        st.markdown("---")
        st.subheader("Prediction Result")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Final Grade (G3)", f"{pred_g3:.2f} / 20")
        m2.metric("Percentage Equivalent", f"{pred_pct:.1f}%")
        m3.metric("Grade Momentum (G2 - G1)", f"{trend:+.0f}")
        m4.metric("Expected Status", "Passing" if pred_g3 >= 10 else "At-Risk")

        if pred_g3 < 10:
            st.error(f"**{tier}** — {row['explanation']}")
        elif pred_g3 < 14:
            st.warning(f"**{tier}** — {row['explanation']}")
        else:
            st.success(f"**{tier}** — {row['explanation']}")

        st.markdown("#### Recommended Academic Actions")
        actions: list[str] = []
        if pred_g3 < 10:
            actions.append("Schedule early counselor/teacher outreach and structured Math tutoring.")
        if absences == 0 and g2 < 8:
            actions.append(
                "Verify student engagement immediately: in UCI historical data, low G2 paired with 0 logged absences often signaled final-exam no-shows."
            )
        if absences >= 10:
            actions.append("Address attendance barriers — high absenteeism lowers final performance.")
        if studytime <= 1:
            actions.append("Increase structured weekly Math practice from <2h to at least 2–5h.")
        if not actions:
            actions.append("Student is on track — reinforce consistent study habits ahead of final exams.")
        for act in actions:
            st.write(f"- {act}")

    with st.expander("Explore Model Benchmarks & Key Insights"):
        leaderboard = get_model_leaderboard()
        if leaderboard is not None:
            st.dataframe(leaderboard.round(4), width="stretch")
        chart_path = VIZ_DIR / "07_model_comparison.png"
        imp_path = VIZ_DIR / "09_feature_importance_and_permutation.png"
        if chart_path.exists():
            st.image(str(chart_path), caption="Model Comparison (5-Fold CV & Hold-out Test)")
        if imp_path.exists():
            st.image(str(imp_path), caption="Feature Importance & Permutation Analysis")


if __name__ == "__main__":
    main()
