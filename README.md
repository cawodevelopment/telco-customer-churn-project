# Telco Customer Churn Prediction API

A machine learning API that predicts whether a telecommunications customer is likely to churn (leave their provider). The system uses four classification models trained on the IBM Telco Customer Churn dataset.

## Machine Learning Models

The API provides predictions using four different classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)

Each model returns a churn prediction and an estimated churn probability.

## Getting Started

Run the following docker command (provided you have docker downloaded):

```bash
docker compose up
```

The API will be available at:

```text
http://127.0.0.1:8000
```

To stop the application:

```bash
docker compose down
```

## Using the API

The API provides four POST endpoints, one for each machine learning model.

| Model | Endpoint |
|---|---|
| Logistic Regression | `/predict/logistic-regression` |
| Decision Tree | `/predict/decision-tree` |
| Random Forest | `/predict/random-forest` |
| Support Vector Machine | `/predict/support-vector-machine` |

### Swagger UI

FastAPI automatically generates interactive API documentation.

Open the following URL in your browser:

```text
http://127.0.0.1:8000/docs
```

To make a prediction, make a post request to one of the model endpoints with a request of the following shape.

### Example Request

The following JSON represents a telecommunications customer:

```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5,
  "TotalCharges": 1026.0
}
```

Use this same request body for any of the four prediction endpoints.

### Example Response

```json
{
  "model": "logistic_regression",
  "prediction": "Yes",
  "churn_probability": 0.6241
}
```

The response contains:

- **model:** The classification model used.
- **prediction:** Whether the customer is predicted to churn (`Yes` or `No`).
- **churn_probability:** The estimated probability of churn, expressed as a decimal between 0 and 1.

For example, a probability of `0.6241` represents an estimated 62.41% probability of churn.

Probabilities may differ between models because each algorithm learns patterns in the data differently.

## Input Validation

The API uses Pydantic to validate incoming customer information.

Examples of validation rules include:

- `gender` must be either `Male` or `Female`.
- `SeniorCitizen` must be `0` or `1`.
- `tenure` must be between 0 and 72 months.
- `MonthlyCharges` and `TotalCharges` must be non-negative numbers.
- Categorical fields must contain one of the permitted values defined in the request schema.

Invalid requests return a validation error.

## Preprocessing

Before a prediction is made, customer information goes through the following preprocessing steps:

1. Convert the request into a Pandas DataFrame.
2. Apply one-hot encoding to categorical features.
3. Align the resulting columns with the feature columns used during model training.
4. Scale numerical features using the previously trained StandardScaler.
5. Pass the processed data to the selected classification model.

The trained models, scaler and feature column definitions are loaded from the `models/` directory using Joblib.

## Project Structure

```text
telco-customer-churn-project/
│
├── app/
│   ├── main.py
│   └── train.py
│
├── models/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── support_vector_machine.joblib
│   ├── scaler.joblib
│   └── feature_columns.joblib
│
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
├── Dockerfile
├── compose.yml
└── README.md
```

## Dataset

The project uses the IBM Telco Customer Churn dataset, which contains telecommunications customer information, including:

- Customer demographics
- Account information
- Subscription services
- Contract details
- Payment methods
- Monthly and total charges
- Customer churn status

Dataset source: [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Purpose

This project demonstrates the development and deployment of machine learning classification models through a REST API. It allows users to submit customer information and compare churn predictions across multiple classification algorithms.