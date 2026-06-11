import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
print("Loading Dataset...")

df = pd.read_csv("customer_churn.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nCleaning Data...")

if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

df.fillna(df.median(numeric_only=True), inplace=True)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nGenerating Visualizations...")

plt.figure(figsize=(6,4))
sns.countplot(x="Churn", data=df)
plt.title("Customer Churn Distribution")
plt.show()

if "MonthlyCharges" in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(
        data=df,
        x="MonthlyCharges",
        hue="Churn",
        kde=True
    )
    plt.title("Monthly Charges Distribution")
    plt.show()

print("\nEncoding Data...")

le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])


X = df.drop("Churn", axis=1)
y = df["Churn"]

print("\nFeatures:")
print(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))


print("\nTraining Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(round(accuracy * 100, 2), "%")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6,4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(importance.head(10))

plt.figure(figsize=(10,6))
sns.barplot(
    x="Importance",
    y="Feature",
    data=importance.head(10)
)
plt.title("Top 10 Feature Importance")
plt.show()


joblib.dump(
    model,
    "customer_churn_model.pkl"
)

print("\nModel Saved Successfully!")
print("File: customer_churn_model.pkl")



print("\nFuture Prediction Example")

sample_customer = X.iloc[[0]]

prediction = model.predict(sample_customer)

if prediction[0] == 1:
    print("Prediction: Customer Will Churn")
else:
    print("Prediction: Customer Will Stay")


print("\nCustomer Churn Prediction Project Completed Successfully!")