#!/usr/bin/env python3
import io
import os
import zipfile
import pandas as pd
import numpy as np
import joblib
import sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score

# === CONFIGURATION ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(BASE_DIR, "bank+marketing.zip")
DROP_DURATION = True
SAVE_MODEL_PATH = os.path.join(BASE_DIR, "bank_decision_tree_model.joblib")
RANDOM_STATE = 42

print(f"INFO: scikit-learn version: {sklearn.__version__}")

def find_any_csv_in_zip(zip_path):
    def search_zip(zf):
        for name in zf.namelist():
            if name.lower().endswith(".csv"):
                return zf.read(name), name
            elif name.lower().endswith(".zip"):
                data = zf.read(name)
                with zipfile.ZipFile(io.BytesIO(data)) as inner_zip:
                    result = search_zip(inner_zip)
                    if result: return result
        return None
    with zipfile.ZipFile(zip_path, "r") as main_zip:
        result = search_zip(main_zip)
        if not result: raise FileNotFoundError("No CSV found inside ZIP.")
        return result

def load_bank_df_from_zip(zip_path):
    csv_bytes, csv_name = find_any_csv_in_zip(zip_path)
    print(f"DONE: Found CSV inside ZIP: {csv_name}")
    df = pd.read_csv(io.BytesIO(csv_bytes), sep=";")
    return df

def train_decision_tree(df, drop_duration=True):
    print(f"Dataset shape: {df.shape}")
    if drop_duration and "duration" in df.columns:
        df = df.drop(columns=["duration"])
    df["y"] = df["y"].map({"no": 0, "yes": 1}).astype(int)
    X = df.drop(columns=["y"])
    y = df["y"]
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    ohe_params = {"handle_unknown": "ignore", "sparse_output": False}
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(**ohe_params), categorical_cols),
        ("num", StandardScaler(), numeric_cols),
    ])
    
    clf = DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced")
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    
    param_grid = {
        "classifier__max_depth": [3, 5, 8, 12],
        "classifier__min_samples_split": [2, 10],
    }
    print("START: Training with GridSearchCV...")
    gs = GridSearchCV(pipeline, param_grid=param_grid, scoring="f1", cv=3, n_jobs=1, verbose=1)
    gs.fit(X_train, y_train)
    print(f"DONE: Best Parameters: {gs.best_params_}")
    
    best_model = gs.best_estimator_
    y_pred = best_model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    return best_model

if __name__ == "__main__":
    if not os.path.exists(ZIP_PATH):
        print(f"ERROR: ZIP not found at {ZIP_PATH}")
    else:
        df = load_bank_df_from_zip(ZIP_PATH)
        model = train_decision_tree(df, drop_duration=DROP_DURATION)
        joblib.dump(model, SAVE_MODEL_PATH)
        print(f"DONE: Model saved to: {SAVE_MODEL_PATH}")
