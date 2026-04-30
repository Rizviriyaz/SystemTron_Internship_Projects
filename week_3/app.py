import streamlit as st
import pandas as pd
import joblib

# === CONFIGURATION ===
MODEL_PATH = "bank_decision_tree_model.joblib"

# Load model
model = joblib.load(MODEL_PATH)

st.title("💰 Bank Marketing Decision Tree Predictor")
st.write(
    "Predict whether a customer will subscribe to a term deposit based on their demographics and behavior."
)

# Sidebar inputs for a single customer
st.sidebar.header("Customer Information")

age = st.sidebar.number_input("Age", 18, 100, 35)
job = st.sidebar.selectbox(
    "Job",
    [
        "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
        "retired", "self-employed", "services", "student", "technician", "unemployed", "unknown"
    ],
)
marital = st.sidebar.selectbox("Marital Status", ["married", "single", "divorced"])
education = st.sidebar.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"])
default = st.sidebar.selectbox("Has credit default?", ["yes", "no"])
balance = st.sidebar.number_input("Balance", -10000, 100000, 500)
housing = st.sidebar.selectbox("Has housing loan?", ["yes", "no"])
loan = st.sidebar.selectbox("Has personal loan?", ["yes", "no"])
contact = st.sidebar.selectbox("Contact Type", ["cellular", "telephone", "unknown"])
day = st.sidebar.number_input("Last contact day of month", 1, 31, 15)
month = st.sidebar.selectbox(
    "Last contact month",
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
)
campaign = st.sidebar.number_input("Number of contacts during campaign", 1, 50, 1)
pdays = st.sidebar.number_input("Days since last contact (-1 if none)", -1, 999, -1)
previous = st.sidebar.number_input("Number of previous contacts", 0, 50, 0)
poutcome = st.sidebar.selectbox("Outcome of previous campaign", ["failure", "success", "other", "unknown"])

# Button to predict
if st.button("Predict"):
    input_df = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": day,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }])

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.success(f"The model predicts: YES ✅ (Probability: {prob:.2f})")
    else:
        st.warning(f"The model predicts: NO ❌ (Probability: {prob:.2f})")
