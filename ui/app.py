import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Load the trained pipeline and data
# -----------------------------
script_dir = os.path.dirname(__file__)
pipeline_path = os.path.join(script_dir, "..", "models", "heart_disease_model_pipeline.pkl")
pipeline = joblib.load(pipeline_path)

st.title("❤️ Heart Disease Risk Predictor")

st.write("Enter patient health details below:")

# Collect user inputs
age = st.number_input("Age", 20, 100, 50)
sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
chol = st.number_input("Serum Cholestoral (mg/dl)", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)", [0, 1])
restecg = st.selectbox("Resting ECG results (0-2)", [0, 1, 2])
thalach = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)
exang = st.selectbox("Exercise Induced Angina (1 = Yes, 0 = No)", [0, 1])
oldpeak = st.number_input("ST depression induced by exercise", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope of the peak exercise ST segment (0-2)", [0, 1, 2])
ca = st.selectbox("Number of major vessels (0-3)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia (1 = Normal, 2 = Fixed defect, 3 = Reversible defect)", [1, 2, 3])

# Put into DataFrame
input_df = pd.DataFrame([{
    "age": age,
    "sex": sex,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalach": thalach,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal
}])

# 🔥 Fix: One-hot encode user input to match training features
expected_features = pipeline.feature_names_in_  # features from training
input_encoded = pd.get_dummies(
    input_df,
    columns=["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
    drop_first=False
)

# Align with training columns (fill missing with 0)
input_encoded = input_encoded.reindex(columns=expected_features, fill_value=0)

# Predict
if st.button("Predict"):
    prediction = pipeline.predict(input_encoded)[0]
    if prediction == 1:
        st.error("⚠️ High risk of Heart Disease")
    else:
        st.success("✅ Low risk of Heart Disease")