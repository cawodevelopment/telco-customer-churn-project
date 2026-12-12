from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
import joblib
import pandas as pd
import json

class RequestSchema(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=72)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

models = {
    "logistic_regression": joblib.load("models/logistic_regression.joblib"),
    "decision_tree": joblib.load("models/decision_tree.joblib"),
    "random_forest": joblib.load("models/random_forest.joblib"),
    "support_vector_machine": joblib.load("models/support_vector_machine.joblib")
}

scaler = joblib.load("models/scaler.joblib")
feature_columns = joblib.load("models/feature_columns.joblib")

numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

with open("models/metrics.json", "r") as file:
    metrics = json.load(file)

app = FastAPI()

def preprocess_input(request: RequestSchema):
    df = pd.DataFrame([request.model_dump()])
    df = pd.get_dummies(df, dtype=int)
    df = df.reindex(columns=feature_columns, fill_value=0)
    df[numerical_features] = scaler.transform(df[numerical_features])
    return df

def predict(request: RequestSchema, model_name: str):
    model = models[model_name]
    X = preprocess_input(request)
    prediction = model.predict(X)[0]
    churn_probability = model.predict_proba(X)[0][1]

    return {
        "model": model_name,
        "prediction": "Yes" if prediction == 1 else "No",
        "churn_probability": round(float(churn_probability), 4)
    }

@app.get("/metrics")
def get_metrics():
    return metrics

@app.post("/predict/logistic-regression")
def logistic_regression_predict(request: RequestSchema):
    return predict(request, "logistic_regression")


@app.post("/predict/decision-tree")
def decision_tree_predict(request: RequestSchema):
    return predict(request, "decision_tree")


@app.post("/predict/random-forest")
def random_forest_predict(request: RequestSchema):
    return predict(request, "random_forest")


@app.post("/predict/support-vector-machine")
def support_vector_machine_predict(request: RequestSchema):
    return predict(request, "support_vector_machine")