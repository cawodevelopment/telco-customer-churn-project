from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return "Running..."

@app.get("/metrics")
def metrics():
    return "Here are the metrics"

@app.post("/logistic-regression")
def logistic_regression_predict():
    return {"model": "logistic regression"}

@app.post("/decision-tree")
def decision_tree_predict():
    return {"model": "decision tree"}

@app.post("/random-forest")
def random_forest_predict():
    return {"model": "random forest"}

@app.post("/support-vector-machine")
def support_vector_machine_predict():
    return {"model": "support vector machine"}

@app.post("/naive-bayes")
def naive_bayes_predict():
    return {"model": "naive bayes"}