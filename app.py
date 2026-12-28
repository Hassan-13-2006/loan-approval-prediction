
import streamlit as st
import pandas as pd
import joblib

# Load saved model and preprocessor
model = joblib.load("loan_approval_model.pkl")
preprocessor = joblib.load("loan_preprocessor.pkl")

# Page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# Application title
st.title("🏦 Loan Approval Prediction System")
st.write("Enter applicant details to predict loan approval.")

st.divider()

# Applicant information
st.subheader("Applicant Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox(
        "Dependents", ["0", "1", "2", "3+"]
    )
    education = st.selectbox(
        "Education", ["Graduate", "Not Graduate"]
    )
    self_employed = st.selectbox(
        "Self Employed", ["Yes", "No"]
    )

with col2:
    applicant_income = st.number_input(
    "Applicant Income (₹)",
    min_value=0,
    value=10000,
    format="%.0f"
)

    coapplicant_income = st.number_input(
    "Coapplicant Income (₹)",
    min_value=0,
    value=0,
    format="%.0f"
)
    loan_amount = st.number_input(
    "Loan Amount (₹)",
    min_value=1000.0,
    value=150000.0,
    step=10000.0,
    help="Enter the full loan amount in rupees. Example: ₹5,00,000.",
    format="%.0f"
   )
    loan_amount_term = st.number_input(
    "Loan Repayment Period (Months)",
    min_value=1,
    max_value=480,
    value=360,
    step=1,
    help="Enter repayment duration in months. Example: 24 months = 2 years; 360 months = 30 years."
    )
    st.caption(
    f"Repayment period: {loan_amount_term // 12} years and {loan_amount_term % 12} months"
   )
    credit_history = st.selectbox(
        "Credit History", [1.0, 0.0],
        format_func=lambda x: "Good" if x == 1.0 else "Poor"
    )

property_area = st.selectbox(
    "Property Area", ["Urban", "Semiurban", "Rural"]
)

st.divider()

# Prediction button
if st.button("Predict Loan Approval", type="primary"):

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount / 1000,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    # Preprocess input
    processed_data = preprocessor.transform(input_data)

    # Make prediction
    prediction = model.predict(processed_data)[0]
    
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("✅ Congratulations! The loan is likely to be approved.")
    else:
        st.error("❌ Unfortunately, the loan is likely to be rejected.")    

    st.caption(
        "This is a machine learning prediction, not an actual bank decision."
    )
