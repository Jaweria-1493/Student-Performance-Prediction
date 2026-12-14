"""
Student Performance Prediction System - Streamlit web app.
First run:  python train_models.py student_performance.csv
Then run:   streamlit run app.py
"""
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))


def find(name):
    """Find a file in models/, plots/ or the main folder (works with any GitHub upload layout)."""
    for sub in ("models", "plots", ""):
        p = os.path.join(BASE, sub, name)
        if os.path.exists(p):
            return p
    return os.path.join(BASE, name)

import numpy as np
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Student Performance Prediction System", page_icon="🎓", layout="wide")

FEATURES = ["weekly_self_study_hours", "attendance_percentage", "class_participation"]
GRADES = ["A", "B", "C", "D", "F"]


@st.cache_resource
def load_models():
    return {
        "Linear Regression": joblib.load(find("linear_regression.joblib")),
        "Logistic Regression": joblib.load(find("logistic_regression.joblib")),
        "KNN": joblib.load(find("knn.joblib")),
        "Decision Tree": joblib.load(find("decision_tree.joblib")),
        "KMeans": joblib.load(find("kmeans.joblib")),
    }


@st.cache_data
def load_results():
    return json.load(open(find("results.json")))


models = load_models()
res = load_results()

page = st.sidebar.radio("Menu", ["Predict", "Dashboard", "About"])
st.sidebar.markdown("---")
st.sidebar.caption("Student Performance Prediction System")

# --------------------------------------------------------------------------- Predict
if page == "Predict":
    st.title("🎓 Student Performance Prediction")
    st.write("Enter the student's details to see the predicted marks, grade and group.")

    c1, c2, c3 = st.columns(3)
    study = c1.slider("Weekly self-study hours", 0.0, 40.0, 15.0, 0.5)
    attend = c2.slider("Attendance (%)", 50.0, 100.0, 85.0, 0.5)
    partic = c3.slider("Class participation (0-10)", 0.0, 10.0, 6.0, 0.1)
    clf_name = st.selectbox("Model used for grade prediction",
                            ["Logistic Regression", "Decision Tree", "KNN"])

    if st.button("Predict", type="primary"):
        x = pd.DataFrame([[study, attend, partic]], columns=FEATURES)
        score = float(np.clip(models["Linear Regression"].predict(x)[0], 0, 100))
        clf = models[clf_name]
        grade = clf.predict(x)[0]
        proba = dict(zip(clf.classes_, clf.predict_proba(x)[0]))

        km = models["KMeans"]
        kx = km["scaler"].transform(pd.DataFrame([[study, score]], columns=km["features"]))
        group = km["names"][int(km["kmeans"].predict(kx)[0])]

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted total score (Linear Regression)", f"{score:.1f} / 100")
        m2.metric(f"Predicted grade ({clf_name})", grade)
        m3.metric("Student group (K-Means)", group)

        if group.startswith("Weak"):
            st.warning("This student may need extra help. More weekly self-study is the strongest way to improve the result.")
        elif group == "Average":
            st.info("This student is doing average. A few more study hours per week can push the grade up.")
        else:
            st.success("This student is likely to do very well.")

        st.subheader("Probability of each grade")
        st.bar_chart(pd.Series({g: proba.get(g, 0.0) for g in GRADES}))
        st.caption("The prediction is an estimate based on past data, not a guarantee.")

# --------------------------------------------------------------------------- Dashboard
elif page == "Dashboard":
    st.title("📊 Dashboard")

    a, b, c, d = st.columns(4)
    a.metric("Students in dataset", f"{res['rows']:,}")
    b.metric("Linear Regression R²", res["linear_regression"]["R2"])
    c.metric("Linear Regression MAE", f"{res['linear_regression']['MAE']} marks")
    d.metric("Best classifier", res["best_classifier"].replace("_", " ").title())

    st.subheader("Data overview")
    c1, c2, c3 = st.columns(3)
    c1.image(find("score_distribution.png"), caption="Total score distribution")
    c2.image(find("grade_distribution.png"), caption="Students per grade")
    c3.image(find("correlation.png"), caption="Correlation matrix")

    st.subheader("Supervised models")
    comp = pd.DataFrame({
        "Model": ["Logistic Regression", "KNN", "Decision Tree"],
        "Accuracy": [res[m]["accuracy"] for m in ["logistic_regression", "knn", "decision_tree"]],
        "Precision (macro)": [res[m]["precision_macro"] for m in ["logistic_regression", "knn", "decision_tree"]],
        "Recall (macro)": [res[m]["recall_macro"] for m in ["logistic_regression", "knn", "decision_tree"]],
        "F1 (macro)": [res[m]["f1_macro"] for m in ["logistic_regression", "knn", "decision_tree"]],
    })
    st.dataframe(comp, hide_index=True, width='stretch')
    c1, c2 = st.columns(2)
    c1.image(find("model_comparison.png"), caption="Model comparison")
    c2.image(find("confusion_matrix_best.png"), caption="Confusion matrix of best model")
    c1, c2 = st.columns(2)
    c1.image(find("linear_actual_vs_pred.png"), caption="Linear Regression")
    c2.image(find("decision_tree.png"), caption="Decision Tree")

    st.subheader("K-Means student groups")
    c1, c2 = st.columns(2)
    c1.image(find("kmeans_elbow.png"), caption="Elbow method and silhouette score")
    c2.image(find("kmeans_clusters.png"), caption="Three student groups")
    st.dataframe(pd.DataFrame(res["kmeans"]["cluster_summary"]).T.rename_axis("Group"),
                 width='stretch')

# --------------------------------------------------------------------------- About
else:
    st.title("About the project")
    st.write(
        "This system predicts the performance of a student from weekly self-study hours, "
        "attendance and class participation. Linear Regression predicts the total score, "
        "Logistic Regression, KNN and Decision Tree predict the grade (A to F), and "
        "K-Means divides students into three groups so a teacher can find weak students early."
    )
    st.write(f"Dataset size: {res['rows']:,} students. Training rows: {res['train_size']:,}, "
             f"test rows: {res['test_size']:,}. KNN was trained on a random sample of "
             f"{res['knn']['trained_on_rows'] + res['knn']['tested_on_rows']:,} rows because KNN is slow on very large data.")
