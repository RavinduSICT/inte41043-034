
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Student Early Warning System",
    page_icon="🎓",
    layout="centered"
)

# Load fitted model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# Application title
st.title("🎓 Student Early Warning System")
st.write(
    "Enter the student's academic and personal details "
    "to predict the probability of passing the final examination."
)

st.divider()

# Input widgets
st.subheader("Student Information")

col1, col2 = st.columns(2)

with col1:
    attendance_pct = st.number_input(
        "Attendance (%)",
        min_value=0.0,
        max_value=100.0,
        value=75.0
    )

    study_hours_week = st.number_input(
        "Study Hours per Week",
        min_value=0.0,
        value=8.0
    )

    assignment_avg = st.number_input(
        "Assignment Average",
        min_value=0.0,
        max_value=100.0,
        value=60.0
    )

    mid_exam_mark = st.number_input(
        "Mid Exam Mark",
        min_value=0.0,
        max_value=100.0,
        value=50.0
    )

    lab_hours_week = st.number_input(
        "Lab Hours per Week",
        min_value=0.0,
        value=5.0
    )

with col2:
    part_time_job = st.selectbox(
        "Part-time Job",
        ["Yes", "No"]
    )

    internet_access = st.selectbox(
        "Internet Access",
        ["Yes", "No"]
    )

    distance_km = st.number_input(
        "Distance from University (km)",
        min_value=0.0,
        value=20.0
    )

    al_stream = st.selectbox(
        "A/L Stream",
        ["Physical Science", "Arts", "Commerce", "Technology"]
    )

    sleep_hours = st.number_input(
        "Sleep Hours per Day",
        min_value=0.0,
        max_value=24.0,
        value=6.5
    )

st.divider()

# Prediction button
if st.button("Predict Student Result", type="primary"):

    # Create one-row DataFrame with training column names
    student_data = pd.DataFrame([{
        "attendance_pct": attendance_pct,
        "study_hours_week": study_hours_week,
        "assignment_avg": assignment_avg,
        "mid_exam_mark": mid_exam_mark,
        "lab_hours_week": lab_hours_week,
        "part_time_job": part_time_job,
        "internet_access": internet_access,
        "distance_km": distance_km,
        "al_stream": al_stream,
        "sleep_hours": sleep_hours
    }])

    # Predict result
    prediction = model.predict(student_data)[0]

    # Predict probability of passing
    probability = model.predict_proba(student_data)[0][1] * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("🎉 Prediction: PASS")
    else:
        st.error("⚠️ Prediction: FAIL")

    st.metric(
        label="Probability of Passing",
        value=f"{probability:.2f}%"
    )

    st.progress(float(probability / 100))

    st.write("Student input details:")
    st.dataframe(student_data, use_container_width=True)
