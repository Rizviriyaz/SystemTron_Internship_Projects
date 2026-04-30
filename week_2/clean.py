# Titanic Data Cleaning & EDA (Important Graphs Only)

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set(style="whitegrid")

# 2. Load dataset
df = pd.read_csv("train.csv")

# 3. Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].median())          # Fill Age
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])  # Fill Embarked
df.drop('Cabin', axis=1, inplace=True)                   # Drop Cabin column

# 4. Convert categorical variables
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# 5. Feature Engineering
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Extract Title
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
df['Title'] = df['Title'].replace(['Mlle','Ms'], 'Miss')
df['Title'] = df['Title'].replace('Mme', 'Mrs')
df = pd.get_dummies(df, columns=['Title'], drop_first=True)

# Drop unnecessary columns
df.drop(['PassengerId', 'Name', 'Ticket'], axis=1, inplace=True)

# -----------------------------
# 6. Exploratory Data Analysis
# -----------------------------

# 6.1 Target variable distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title('Survival Count')
plt.show()

# 6.2 Survival rate by Sex
plt.figure(figsize=(6,4))
sns.barplot(x='Sex', y='Survived', data=df)
plt.title('Survival Rate by Sex')
plt.show()

# 6.3 Survival rate by Pclass
plt.figure(figsize=(6,4))
sns.barplot(x='Pclass', y='Survived', data=df)
plt.title('Survival Rate by Passenger Class')
plt.show()

# 6.4 Age distribution by Survival
plt.figure(figsize=(6,4))
sns.kdeplot(df[df['Survived']==0]['Age'], label='Not Survived', shade=True)
sns.kdeplot(df[df['Survived']==1]['Age'], label='Survived', shade=True)
plt.title('Age Distribution by Survival')
plt.xlabel('Age')
plt.legend()
plt.show()

# 6.5 Family size vs Survival
plt.figure(figsize=(6,4))
sns.barplot(x='FamilySize', y='Survived', data=df)
plt.title('Survival Rate by Family Size')
plt.show()

plt.figure(figsize=(8,6))
important_features = ['Survived','Pclass','Sex','Age','Fare','FamilySize']
sns.heatmap(df[important_features].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation of Key Features')
plt.show()
