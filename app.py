# app.py
import os
import json
import joblib
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
import logging
from datetime import datetime

# configure logging to file for monitoring
logging.basicConfig(
    filename="predictions.log",
    level=logging.INFO,
    format="%(asctime)s %(message)s"
)

ARTIFACT_PATH = os.path.join("artifacts", "model.pkl")

# Optionally: support MLflow model loading via env var ML_MODEL_URI
ML_MODEL_URI = os.environ.get("ML_MODEL_URI")  # e.g., "runs:/<run_id>/sklearn-model"
if ML_MODEL_URI:
    import mlflow.sklearn
    model = mlflow.sklearn.load_model(ML_MODEL_URI)
else:
    if not os.path.exists(ARTIFACT_PATH):
        raise FileNotFoundError(f"Model not found at {ARTIFACT_PATH}. Run training first.")
    model = joblib.load(ARTIFACT_PATH)

app = FastAPI(title="mlops-capstone-fastapi")

class PredictRequest(BaseModel):
    features: List[float]

class PredictResponse(BaseModel):
    prediction: int
    confidence: float

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    x = [req.features]
    pred = model.predict(x)[0]
    try:
        proba = float(max(model.predict_proba(x)[0]))
    except Exception:
        proba = 1.0
    # log for monitoring
    log_entry = {
        "input": req.features,
        "prediction": int(pred),
        "confidence": proba
    }
    logging.info(json.dumps(log_entry))
    return {"prediction": int(pred), "confidence": proba}

@app.get("/")
def read_root():
    return {"status": "ok", "note": "POST /predict with JSON {\"features\": [..]}"}
