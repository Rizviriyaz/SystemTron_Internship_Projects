import math
import re
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Setup paths
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(base_dir, "IMDb Movies India.csv")
model_path = os.path.join(base_dir, "movie_rating_model.pkl")

# Load
df = pd.read_csv(csv_file, encoding="latin1")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Basic cleaning
df["year"] = df["year"].astype(str).str.extract(r"(\d{4})")[0].astype(float)
def parse_minutes(x):
    m = re.search(r"(\d+)", str(x))
    return int(m.group(1)) if m else np.nan
df["duration_min"] = df["duration"].apply(parse_minutes)
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["votes"] = df["votes"].astype(str).str.replace(",", "", regex=False).apply(lambda v: int(v) if v.isdigit() else np.nan)
df = df.dropna(subset=["rating", "year", "duration_min", "votes"])

# Fast training using only numeric features for this demo to ensure speed
X = df[["year", "duration_min", "votes"]]
y = df["rating"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("START: Training Fast Random Forest Model...")
model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(f"Accuracy (R2): {r2_score(y_test, y_pred):.4f}")

# Save
joblib.dump(model, model_path)
print(f"DONE: Model saved to {model_path}")
