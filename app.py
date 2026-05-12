import streamlit as st
import pickle
import numpy as np

# Load model
import os
model = pickle.load(open(os.path.join(os.path.dirname(__file__), 'diabetes_model.pkl'), 'rb'))

st.title("🩺 Diabetes Prediction App")
st.write("Enter patient details below to predict diabetes risk.")

st.divider()

# Input fields
col1, col2 = st.columns(2)

with col1:
    Pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    Glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
    BloodPressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    SkinThickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

with col2:
    Insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
    BMI = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
    DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
    Age = st.number_input("Age", min_value=1, max_value=120, value=30)

st.divider()

# Predict button
if st.button("Predict", use_container_width=True):
    input_data = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                            Insulin, BMI, DiabetesPedigreeFunction, Age]])
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ High Risk: Patient is likely **Diabetic**")
    else:
        st.success(f"✅ Low Risk: Patient is likely **Non-Diabetic**")
    
    st.metric(label="Diabetes Probability", value=f"{probability * 100:.1f}%")
