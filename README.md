# 🤖 SystemTron: Machine Learning & Deep Learning Curriculum

Welcome to the **SystemTron** project repository! This repository contains a structured, 4-week curriculum designed to master the fundamentals of Machine Learning and Deep Learning through hands-on projects.

## 🚀 Overview

SystemTron is a collection of end-to-end data science projects, starting from basic regression to advanced deep learning classification. Every module includes data cleaning, exploratory data analysis (EDA), model optimization, and a deployment-ready model.

## 📂 Project Structure

### [Week 1: Movie Rating Prediction](week_1/)
*   **Goal**: Predict IMDb ratings for Indian movies.
*   **Algorithm**: Optimized Random Forest Regressor.
*   **Features**: Handled multi-label categorical data (Genre, Directors, Actors) using `MultiLabelBinarizer`.
*   **Optimization**: Hyperparameter tuning via `RandomizedSearchCV`.

### [Week 2: Titanic Survival Prediction](week_2/)
*   **Goal**: Predict passenger survival on the Titanic.
*   **Algorithm**: Random Forest Classifier.
*   **EDA**: Visualized survival rates by class, sex, and family size.
*   **Optimization**: Feature engineering (Title extraction, FamilySize) and hyperparameter tuning.

### [Week 3: Bank Marketing Prediction](week_3/)
*   **Goal**: Predict whether a client will subscribe to a term deposit.
*   **Algorithm**: Decision Tree Classifier (Balanced).
*   **Pipeline**: Automated preprocessing for mixed categorical and numeric data.
*   **Optimization**: Grid search for optimal tree depth and splitting criteria.

### [Week 4: Breast Cancer Detection](week_4/)
*   **Goal**: Binary classification of tumors (Malignant/Benign).
*   **Algorithm**: Deep Learning (Multi-Layer Perceptron).
*   **Architecture**: Sequential NN with Batch Normalization and Dropout.
*   **Optimization**: Adaptive learning rates (`ReduceLROnPlateau`) and Early Stopping.

---

## 🛠️ Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/Rizviriyaz/Major.git
cd SystemTron
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the AI Dashboard
Interact with all models via a premium Streamlit interface:
```bash
streamlit run dashboard.py
```

## 👨‍💻 Author
**Rizvi Riyaz**  
SystemTron Project | 2025
