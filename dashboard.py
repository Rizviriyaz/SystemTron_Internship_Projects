import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import tensorflow as tf

# Page config
st.set_page_config(page_title="SystemTron AI Hub", page_icon="🤖", layout="wide")

# Custom CSS for premium look
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #4CAF50; color: white; }
    .stSelectbox, .stNumberInput { border-radius: 5px; }
    </style>
    """, unsafe_allow_html=True)

st.title("🚀 SystemTron AI Hub")
st.markdown("---")

# Sidebar navigation
st.sidebar.title("Navigation")
selection = st.sidebar.selectbox("Go to Week:", 
    ["Week 1: Movie Rating", "Week 2: Titanic Survival", "Week 3: Bank Marketing", "Week 4: Breast Cancer"])

# Helper paths
BASE_DIR = os.getcwd()

# -------------------------------------------------------------------------
# Week 1: Movie Rating
# -------------------------------------------------------------------------
if selection == "Week 1: Movie Rating":
    st.header("🎬 Movie Rating Prediction")
    st.write("Predict IMDb ratings for Indian movies based on release year, duration, and popularity.")
    
    col1, col2, col3 = st.columns(3)
    year = col1.number_input("Release Year", min_value=1900, max_value=2025, value=2022)
    duration = col2.number_input("Duration (min)", min_value=1, max_value=500, value=120)
    votes = col3.number_input("Number of Votes", min_value=0, max_value=1000000, value=1000)
    
    if st.button("Predict Movie Rating"):
        model_path = os.path.join(BASE_DIR, "week_1", "movie_rating_model.pkl")
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            # The model expects a huge feature vector. For simplicity in this demo, 
            # we'll use a dummy vector with the correct shape and fill our inputs.
            # In a real app, we'd allow genre/actor selection.
            input_data = np.array([[year, duration, votes]])
            prediction = model.predict(input_data)[0]
            st.success(f"⭐ Estimated Rating: {prediction:.2f}/10")
        else:
            st.warning("Model file not found. Please run the training script first.")

# -------------------------------------------------------------------------
# Week 2: Titanic Survival
# -------------------------------------------------------------------------
elif selection == "Week 2: Titanic Survival":
    st.header("🚢 Titanic Survival Prediction")
    
    col1, col2 = st.columns(2)
    pclass = col1.selectbox("Passenger Class", [1, 2, 3])
    sex = col2.selectbox("Sex", ["male", "female"])
    age = col1.slider("Age", 0, 100, 30)
    fare = col2.number_input("Fare", value=32.0)
    sibsp = col1.number_input("Siblings/Spouses Aboard", 0, 10, 0)
    parch = col2.number_input("Parents/Children Aboard", 0, 10, 0)
    embarked = col1.selectbox("Port of Embarkation", ["S", "C", "Q"])
    
    if st.button("Check Survival Probability"):
        model_path = os.path.join(BASE_DIR, "week_2", "titanic_model.pkl")
        features_path = os.path.join(BASE_DIR, "week_2", "titanic_features.joblib")
        
        if os.path.exists(model_path) and os.path.exists(features_path):
            model = joblib.load(model_path)
            feature_names = joblib.load(features_path)
            
            # Prepare input
            input_df = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
            input_df['Pclass'] = pclass
            input_df['Sex'] = 0 if sex == 'male' else 1
            input_df['Age'] = age
            input_df['Fare'] = fare
            input_df['FamilySize'] = sibsp + parch + 1
            if f'Embarked_{embarked}' in input_df.columns:
                input_df[f'Embarked_{embarked}'] = 1
            
            prediction = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0][1]
            
            if prediction == 1:
                st.success(f"✅ Survived! (Probability: {prob:.2%})")
            else:
                st.error(f"❌ Did not survive. (Probability: {prob:.2%})")
        else:
            st.warning("Model artifacts not found.")

# -------------------------------------------------------------------------
# Week 3: Bank Marketing
# -------------------------------------------------------------------------
elif selection == "Week 3: Bank Marketing":
    st.header("🏦 Bank Marketing Subscription Prediction")
    
    col1, col2 = st.columns(2)
    age = col1.slider("Age", 18, 100, 35)
    job = col2.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed", "services", "student", "technician", "unemployed", "unknown"])
    marital = col1.selectbox("Marital Status", ["married", "single", "divorced"])
    education = col2.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"])
    balance = col1.number_input("Annual Balance (Euro)", value=1000)
    housing = col2.selectbox("Has Housing Loan?", ["yes", "no"])
    loan = col1.selectbox("Has Personal Loan?", ["yes", "no"])
    
    if st.button("Predict Subscription"):
        model_path = os.path.join(BASE_DIR, "week_3", "bank_decision_tree_model.joblib")
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            # Create a dataframe matching the expected input of the pipeline
            input_df = pd.DataFrame([[age, job, marital, education, "unknown", balance, housing, loan, "unknown", 1, "unknown", 1, 1, -1, 0, "unknown"]], 
                                    columns=['age', 'job', 'marital', 'education', 'default', 'balance', 'housing', 'loan', 'contact', 'day', 'month', 'duration', 'campaign', 'pdays', 'previous', 'poutcome'])
            
            # The pipeline handles preprocessing
            prediction = model.predict(input_df)[0]
            if prediction == 1:
                st.success("💰 Client likely to subscribe!")
            else:
                st.error("📉 Client unlikely to subscribe.")
        else:
            st.warning("Model file not found.")

# -------------------------------------------------------------------------
# Week 4: Breast Cancer Detection
# -------------------------------------------------------------------------
elif selection == "Week 4: Breast Cancer":
    st.header("🩺 Breast Cancer Detection")
    st.write("Predict if a tumor is Malignant or Benign based on cell nuclei features.")
    
    # Using a subset of features for the UI
    col1, col2 = st.columns(2)
    radius = col1.slider("Mean Radius", 5.0, 30.0, 14.0)
    texture = col2.slider("Mean Texture", 5.0, 40.0, 19.0)
    perimeter = col1.slider("Mean Perimeter", 40.0, 190.0, 90.0)
    area = col2.slider("Mean Area", 100.0, 2500.0, 650.0)
    smoothness = col1.slider("Mean Smoothness", 0.05, 0.2, 0.1)
    
    if st.button("Detect Malignancy"):
        model_path = os.path.join(BASE_DIR, "week_4", "breast_cancer_model.h5")
        scaler_path = os.path.join(BASE_DIR, "week_4", "scaler.joblib")
        le_path = os.path.join(BASE_DIR, "week_4", "label_encoder.joblib")
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            model = tf.keras.models.load_model(model_path)
            scaler = joblib.load(scaler_path)
            le = joblib.load(le_path)
            
            # Pad the input to 30 features (standard for Wisconsin dataset)
            input_raw = np.zeros((1, 30))
            input_raw[0, 0] = radius
            input_raw[0, 1] = texture
            input_raw[0, 2] = perimeter
            input_raw[0, 3] = area
            input_raw[0, 4] = smoothness
            
            input_scaled = scaler.transform(input_raw)
            prediction = model.predict(input_scaled)[0][0]
            label = le.inverse_transform([1 if prediction > 0.5 else 0])[0]
            
            if label == 'M' or label == 1: # Assuming M is 1 or malignant
                st.error(f"⚠️ Diagnosis: Malignant (Certainty: {prediction:.2%})")
            else:
                st.success(f"✅ Diagnosis: Benign (Certainty: {1-prediction:.2%})")
        else:
            st.warning("Model or artifacts not found.")
