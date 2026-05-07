import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load('models/best_model_xgboost.pkl')
scaler = joblib.load('models/scaler.pkl')

st.set_page_config(page_title="Loan Amount Predictor", page_icon="🏦", layout="centered")
st.title("🏦 Loan Amount Predictor")
st.markdown("Enter applicant details below to predict the eligible loan amount.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["No", "Yes"])
    applicant_income = st.number_input("Applicant Income (₹)", min_value=0, value=5000)
    coapplicant_income = st.number_input("Coapplicant Income (₹)", min_value=0, value=0)

with col2:
    loan_amount_term = st.selectbox("Loan Term (days)", [360, 180, 480, 300, 240, 120, 60, 36, 12])
    credit_history = st.selectbox("Credit History", ["Good (1.0)", "Bad (0.0)"])
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

st.divider()

if st.button("Predict Loan Amount", type="primary", use_container_width=True):

    gender_enc = 1 if gender == "Male" else 0
    married_enc = 1 if married == "Yes" else 0
    dependents_enc = 3 if dependents == "3+" else int(dependents)
    education_enc = 0 if education == "Graduate" else 1
    self_employed_enc = 1 if self_employed == "Yes" else 0
    credit_enc = 1.0 if credit_history == "Good (1.0)" else 0.0
    property_enc = {"Urban": 2, "Semiurban": 1, "Rural": 0}[property_area]
    total_income = applicant_income + coapplicant_income

    input_data = pd.DataFrame([[
        gender_enc, married_enc, dependents_enc, education_enc,
        self_employed_enc, applicant_income, coapplicant_income,
        loan_amount_term, credit_enc, property_enc, total_income
    ]], columns=[
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
        'ApplicantIncome', 'CoapplicantIncome', 'Loan_Amount_Term',
        'Credit_History', 'Property_Area', 'TotalIncome'
    ])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    st.success(f"### Estimated Loan Amount: ₹ {prediction * 1000:,.0f}")
    st.info(f"Based on total income of ₹{total_income:,} and {loan_amount_term} day term.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Loan Amount", f"₹{prediction * 1000:,.0f}")
    col2.metric("Monthly EMI (approx)", f"₹{(prediction * 1000) / (loan_amount_term / 30):,.0f}")
    col3.metric("Total Income", f"₹{total_income:,}")