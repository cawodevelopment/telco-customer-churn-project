from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

app = FastAPI()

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

@app.get("/")
def home():
    return "Running..."

@app.get("/metrics")
def metrics():
    return "Here are the metrics"

@app.post("/predict/logistic-regression")
def logistic_regression_predict(request: RequestSchema):
    return {"model": "logistic regression"}

@app.post("/predict/decision-tree")
def decision_tree_predict(request: RequestSchema):
    return {"model": "decision tree"}

@app.post("/predict/random-forest")
def random_forest_predict(request: RequestSchema):
    return {"model": "random forest"}

@app.post("/predict/support-vector-machine")
def support_vector_machine_predict(request: RequestSchema):
    return {"model": "support vector machine"}

@app.post("/predict/naive-bayes")
def naive_bayes_predict(request: RequestSchema):
    return {"model": "naive bayes"}