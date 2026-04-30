# ===========================================================
# 🩺 Breast Cancer Detection Web App
# Author: Rizvi Riyaz | SystemTron Project | 2025
# ===========================================================

import streamlit as st
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------------
# 🧠 Load model and data
# -----------------------------------------------------------
MODEL_PATH = "breast_cancer_model.h5"
DATA_PATH = "data.csv"

st.set_page_config(page_title="Breast Cancer Detection", page_icon="🩺", layout="centered")

st.title("🩷 Breast Cancer Detection using Neural Networks")
st.write("Enter patient data below to predict if the tumor is **Benign (Non-Cancerous)** or **Malignant (Cancerous)**.")

# Load model
model = load_model(MODEL_PATH)

# Load data to get feature names
df = pd.read_csv(DATA_PATH)
# Detect target column automatically
target_candidates = [c for c in df.columns if c.lower() in ("diagnosis","target","label","class","result","status","y")]
target_col = target_candidates[0] if target_candidates else df.columns[-1]

# Drop unnecessary columns
drop_cols = [c for c in df.columns if "id" in c.lower()]
df = df.drop(columns=drop_cols, errors="ignore")

X = df.drop(columns=[target_col])
X = X.select_dtypes(include=[np.number])
X = X.fillna(X.mean())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------------------------------------
# 🧾 Input fields
# -----------------------------------------------------------
st.sidebar.header("🔧 Input Features")

user_input = []
for col in X.columns:
    val = st.sidebar.number_input(f"{col}", float(X[col].min()), float(X[col].max()), float(X[col].mean()))
    user_input.append(val)

input_array = np.array(user_input).reshape(1, -1)
input_scaled = scaler.transform(input_array)

# -----------------------------------------------------------
# 🎯 Prediction
# -----------------------------------------------------------
if st.button("🔍 Predict"):
    pred_prob = model.predict(input_scaled)[0][0]
    pred_label = "Malignant (Cancerous)" if pred_prob > 0.5 else "Benign (Non-Cancerous)"

    st.subheader("Prediction Result")
    if pred_prob > 0.5:
        st.error(f"⚠️ {pred_label}")
    else:
        st.success(f"✅ {pred_label}")

    st.write(f"**Confidence:** {pred_prob*100:.2f}%")

# -----------------------------------------------------------
# 📊 Extra: Show dataset preview
# -----------------------------------------------------------
with st.expander("View sample dataset"):
    st.dataframe(df.head())
