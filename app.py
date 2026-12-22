"""
StudyIQ - AI-Based Student Performance Prediction System (Streamlit app).

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset" / "StudentPerformanceFactors.csv"
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
METRICS_PATH = BASE_DIR / "results" / "model_metrics.json"

st.set_page_config(page_title="StudyIQ", page_icon="🎓", layout="wide")

# ---------- Simple custom styling ----------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(90deg,#1e3a8a,#3b82f6); color: white;
       padding: 1.6rem 2rem; border-radius: 12px; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0; font-size: 2.2rem;}
.hero p {margin: .3rem 0 0 0; font-size: 1.05rem; opacity: .95;}
.result-box {background:#eff6ff; border-left: 6px solid #2563eb; padding: 1.2rem 1.5rem;
             border-radius: 8px; margin-top: 1rem;}
.result-box h2 {margin: 0; color: #1e3a8a;}
</style>
""", unsafe_allow_html=True)


# ---------- Cached loaders ----------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def interpret(score):
    """Turn a predicted score into a simple performance category."""
    if score >= 80:
        return "Excellent", "success", "The student is predicted to perform at an excellent level."
    if score >= 70:
        return "Good", "success", "The student is predicted to perform well. Keep up the routine."
    if score >= 60:
        return "Average", "warning", ("The student is predicted to perform at an average level. "
                                      "More study hours and better attendance may help.")
    return "Needs Improvement", "error", ("The student is at risk of a low score. "
                                          "Extra support, tutoring and regular attendance are recommended.")


# ---------- Dashboard page ----------
def dashboard_page():
    df = load_data()
    m = load_metrics()
    hero("🎓 StudyIQ Dashboard",
         "AI-Based Student Performance Prediction System using a Random Forest Regressor")

    st.write("StudyIQ predicts a student's **examination score** from academic and "
             "personal factors such as study hours, attendance, previous scores and sleep. "
             "Use the sidebar to open the prediction form.")

    # Dataset information
    st.subheader("Dataset Information")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Input Features", df.shape[1] - 1)
    c4.metric("Average Exam Score", f"{df['Exam_Score'].mean():.1f}")
    with st.expander("Preview dataset and missing values"):
        st.dataframe(df.head(10), width="stretch")
        missing = df.isna().sum()
        missing = missing[missing > 0]
        st.write("Columns with missing values (filled during training):")
        st.dataframe(missing.rename("Missing count"))

    # Model performance
    st.subheader("Model Performance (Test Set)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"{m['MAE']:.3f}")
    c2.metric("MSE", f"{m['MSE']:.3f}")
    c3.metric("RMSE", f"{m['RMSE']:.3f}")
    c4.metric("R² Score", f"{m['R2']:.3f}")
    st.caption(f"Random Forest Regressor trained on {m['train_samples']:,} records and "
               f"evaluated on {m['test_samples']:,} unseen records (80:20 split, random_state=42).")

    # Visualizations
    st.subheader("Dataset Visualizations")
    sns.set_theme(style="whitegrid")
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df["Exam_Score"], bins=25, kde=True, color="#3b82f6", ax=ax)
        ax.set_title("Distribution of Exam Scores")
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df, x="Hours_Studied", y="Exam_Score", alpha=0.4,
                        color="#2563eb", ax=ax)
        sns.regplot(data=df, x="Hours_Studied", y="Exam_Score", scatter=False,
                    color="red", ax=ax)
        ax.set_title("Hours Studied vs Exam Score")
        st.pyplot(fig)

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df, x="Attendance", y="Exam_Score", alpha=0.4,
                        color="#16a34a", ax=ax)
        sns.regplot(data=df, x="Attendance", y="Exam_Score", scatter=False,
                    color="red", ax=ax)
        ax.set_title("Attendance vs Exam Score")
        st.pyplot(fig)

    with col4:
        fig, ax = plt.subplots(figsize=(6, 4))
        corr = df.select_dtypes("number").corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                    annot_kws={"size": 7})
        ax.set_title("Correlation Heatmap (numeric features)")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        plt.setp(ax.get_yticklabels(), fontsize=7)
        st.pyplot(fig)

    # Feature importance (values come from train_model.py)
    fi = pd.Series(m["feature_importance"]).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(10, 4))
    fi.plot(kind="barh", color="#3b82f6", ax=ax)
    ax.set_title("Top 10 Most Important Features (Random Forest)")
    ax.set_xlabel("Importance")
    st.pyplot(fig)


# ---------- Prediction page ----------
def prediction_page():
    df = load_data()
    model = load_model()
    m = load_metrics()
    hero("📝 Student Performance Prediction",
         "Enter the student's details to estimate the examination score")

    st.info("Fields marked with * must be filled in. Allowed ranges follow the dataset.")

    def options(col):
        """Dropdown choices come straight from the dataset."""
        return sorted(df[col].dropna().unique().tolist())

    def level_index(opts, default):
        return opts.index(default) if default in opts else 0

    with st.form("prediction_form"):
        st.markdown("#### Academic Details")
        c1, c2, c3 = st.columns(3)
        hours = c1.number_input("Hours Studied per week *", min_value=0, max_value=60,
                                value=None, step=1, placeholder="e.g. 20")
        attendance = c2.number_input("Attendance (%) *", min_value=0, max_value=100,
                                     value=None, step=1, placeholder="e.g. 85")
        prev = c3.number_input("Previous Scores (0-100) *", min_value=0, max_value=100,
                               value=None, step=1, placeholder="e.g. 75")
        c1, c2, c3 = st.columns(3)
        sleep = c1.number_input("Sleep Hours per day *", min_value=0, max_value=24,
                                value=None, step=1, placeholder="e.g. 7")
        tutoring = c2.number_input("Tutoring Sessions per month *", min_value=0, max_value=30,
                                   value=None, step=1, placeholder="e.g. 1")
        physical = c3.number_input("Physical Activity (hrs/week) *", min_value=0, max_value=20,
                                   value=None, step=1, placeholder="e.g. 3")

        st.markdown("#### Personal & Family Factors")
        c1, c2, c3 = st.columns(3)
        parental_inv = c1.selectbox("Parental Involvement", options("Parental_Involvement"),
                                    index=level_index(options("Parental_Involvement"), "Medium"))
        resources = c2.selectbox("Access to Resources", options("Access_to_Resources"),
                                 index=level_index(options("Access_to_Resources"), "Medium"))
        motivation = c3.selectbox("Motivation Level", options("Motivation_Level"),
                                  index=level_index(options("Motivation_Level"), "Medium"))
        income = c1.selectbox("Family Income", options("Family_Income"),
                              index=level_index(options("Family_Income"), "Medium"))
        teacher = c2.selectbox("Teacher Quality", options("Teacher_Quality"),
                               index=level_index(options("Teacher_Quality"), "Medium"))
        peer = c3.selectbox("Peer Influence", options("Peer_Influence"),
                            index=level_index(options("Peer_Influence"), "Neutral"))
        parent_edu = c1.selectbox("Parental Education Level", options("Parental_Education_Level"))
        distance = c2.selectbox("Distance from Home", options("Distance_from_Home"),
                                index=level_index(options("Distance_from_Home"), "Near"))
        school = c3.selectbox("School Type", options("School_Type"))
        gender = c1.selectbox("Gender", options("Gender"))
        extra = c2.selectbox("Extracurricular Activities", options("Extracurricular_Activities"))
        internet = c3.selectbox("Internet Access", options("Internet_Access"),
                                index=level_index(options("Internet_Access"), "Yes"))
        disability = c1.selectbox("Learning Disabilities", options("Learning_Disabilities"))

        submitted = st.form_submit_button("Predict Performance", type="primary")

    if submitted:
        required = {"Hours Studied": hours, "Attendance": attendance, "Previous Scores": prev,
                    "Sleep Hours": sleep, "Tutoring Sessions": tutoring,
                    "Physical Activity": physical}
        empty = [name for name, value in required.items() if value is None]
        if empty:
            # Input validation: stop if any required field is empty
            st.error("Please fill in all required fields: " + ", ".join(empty))
        else:
            row = pd.DataFrame([{
                "Hours_Studied": hours, "Attendance": attendance,
                "Parental_Involvement": parental_inv, "Access_to_Resources": resources,
                "Extracurricular_Activities": extra, "Sleep_Hours": sleep,
                "Previous_Scores": prev, "Motivation_Level": motivation,
                "Internet_Access": internet, "Tutoring_Sessions": tutoring,
                "Family_Income": income, "Teacher_Quality": teacher,
                "School_Type": school, "Peer_Influence": peer,
                "Physical_Activity": physical, "Learning_Disabilities": disability,
                "Parental_Education_Level": parent_edu, "Distance_from_Home": distance,
                "Gender": gender,
            }])
            score = float(min(max(model.predict(row)[0], 0), 100))
            label, level, advice = interpret(score)

            st.markdown(f'<div class="result-box"><p style="margin:0">Predicted Exam Score</p>'
                        f'<h2>{score:.1f} / 100</h2></div>', unsafe_allow_html=True)
            st.progress(int(round(score)))
            getattr(st, level)(f"**Performance Level: {label}.** {advice}")

            st.markdown("#### Model Information")
            c1, c2, c3 = st.columns(3)
            c1.metric("Algorithm", "Random Forest")
            c2.metric("Typical error (MAE)", f"± {m['MAE']:.2f} marks")
            c3.metric("R² Score", f"{m['R2']:.3f}")

    st.warning("**Disclaimer:** Predictions are estimates based on patterns in historical data. "
               "They are not guaranteed examination results.")


# ---------- Navigation ----------
st.sidebar.title("🎓 StudyIQ")
page = st.sidebar.radio("Navigation", ["Dashboard", "Student Performance Prediction"])
st.sidebar.caption("AI-Based Student Performance Prediction System")

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("Model not found. Run `python train_model.py` first.")
elif page == "Dashboard":
    dashboard_page()
else:
    prediction_page()
