import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("student_model.pkl")

# Page Title
st.title("Student Performance Prediction App")

st.write("Enter student details to predict performance index.")

# Inputs
hours = st.number_input(
    "Hours Studied",
    min_value=0.0,
    max_value=24.0,
    step=0.5
)

previous_scores = st.number_input(
    "Previous Scores",
    min_value=0.0,
    max_value=100.0,
    step=1.0
)

activities = st.selectbox(
    "Extracurricular Activities",
    ["Yes", "No"]
)

sleep_hours = st.number_input(
    "Sleep Hours",
    min_value=0.0,
    max_value=24.0,
    step=0.5
)

sample_papers = st.number_input(
    "Sample Papers Practiced",
    min_value=0.0,
    step=1.0
)

# Convert categorical value
if activities == "Yes":
    activities = 1
else:
    activities = 0

# Prediction Button
if st.button("Predict Performance"):

    features = np.array([[
        hours,
        previous_scores,
        activities,
        sleep_hours,
        sample_papers
    ]])

    prediction = model.predict(features)

    st.success(
        f"Predicted Performance Index: {round(prediction[0], 2)}"
    )