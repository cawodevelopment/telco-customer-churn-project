import joblib
import pandas as pd
import json
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier 
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split  
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


#Load dataset

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

#Convert missing values in TotalCharges to NaN, then impute the median values for NaN

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

#Remove customerID, as it does not affect churn rate

df = df.drop(columns="customerID")

#Binarise target column

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

#Convert categories into numerical features

df = pd.get_dummies(df, drop_first=True, dtype=int)

#Identify numerical features

numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

#Split dataset between features and target

X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#Scale numerical columns

scaler = StandardScaler()

X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])
X_test[numerical_features] = scaler.transform(X_test[numerical_features])

#Export scaler and feature names

joblib.dump(scaler, "models/scaler.joblib")
joblib.dump(X_train.columns.tolist(), "models/feature_columns.joblib")

#Train models and export evaluation metrics

models = {
    "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "decision_tree": DecisionTreeClassifier(class_weight="balanced", random_state=42, max_depth=5),
    "random_forest": RandomForestClassifier(class_weight="balanced", random_state=42, max_depth=5),
    "support_vector_machine": SVC(class_weight="balanced", probability=True)
}

metrics = {}

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics[name] = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4)
    }

    joblib.dump(model, f"models/{name}.joblib")

#Export metrics to JSON

with open("models/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)