import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(base_dir, "train.csv")
df = pd.read_csv(train_path)

# 2. Preprocessing (matching clean.py logic)
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df.drop('Cabin', axis=1, inplace=True)
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
df['Title'] = df['Title'].replace(['Mlle','Ms'], 'Miss')
df['Title'] = df['Title'].replace('Mme', 'Mrs')
# Group rare titles
df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
df = pd.get_dummies(df, columns=['Title'], drop_first=True)
df.drop(['PassengerId', 'Name', 'Ticket'], axis=1, inplace=True)

# 3. Features and Target
X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Hyperparameter Tuning
print("START: Hyperparameter Tuning for Titanic...")
param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 5, 10, 15],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf = RandomForestClassifier(random_state=42)
random_search = RandomizedSearchCV(rf, param_dist, n_iter=10, cv=3, random_state=42, n_jobs=1)
random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_
print(f"DONE: Best Params: {random_search.best_params_}")

# 5. Evaluation
y_pred = best_model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# 6. Save Model
model_path = os.path.join(base_dir, "titanic_model.pkl")
joblib.dump(best_model, model_path)
# Save features list for the dashboard
features_path = os.path.join(base_dir, "titanic_features.joblib")
joblib.dump(list(X.columns), features_path)
print(f"DONE: Model saved to {model_path}")
