import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# 1. Setup paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "breast_cancer_model.h5")

# 2. Load and Preprocess
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Data not found at {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
target_col = "diagnosis" if "diagnosis" in df.columns else df.columns[1]
df = df.drop(columns=[c for c in df.columns if "id" in c.lower() or "unnamed" in c.lower()], errors="ignore")

le = LabelEncoder()
y = le.fit_transform(df[target_col])
X = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# 3. Optimized Model Architecture
model = Sequential([
    Dense(64, input_dim=X_train.shape[1], activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 4. Callbacks
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.0001)

# 5. Train
print("START: Training Optimized Neural Network...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=16,
    verbose=1,
    callbacks=[early_stop, reduce_lr]
)

# 6. Evaluate and Save
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"DONE: Model Accuracy: {acc*100:.2f}%")

model.save(MODEL_PATH)
# Save labels and scaler for dashboard
import joblib
joblib.dump(le, os.path.join(BASE_DIR, "label_encoder.joblib"))
joblib.dump(scaler, os.path.join(BASE_DIR, "scaler.joblib"))
print(f"DONE: Model and artifacts saved in {BASE_DIR}")
