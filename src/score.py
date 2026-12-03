"""FastAPI scoring service: GET /health and POST /predict.

The saved pipeline does its own preprocessing, so a request only needs the six raw fields.
"""

import os
from functools import cache

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# The container sets MODEL_PATH=/app/models/model.pkl. Default is the repo's models/model.pkl.
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "model.pkl"),
)

app = FastAPI(title="Fraud Detection Scoring API", version="1.0.0")


@cache
def get_model():
    return joblib.load(MODEL_PATH)


class Transaction(BaseModel):
    type: str = Field(..., examples=["TRANSFER"])
    amount: float = Field(..., ge=0)
    oldbalanceOrg: float = Field(..., ge=0)
    newbalanceOrig: float = Field(..., ge=0)
    oldbalanceDest: float = Field(..., ge=0)
    newbalanceDest: float = Field(..., ge=0)


@app.get("/health")
def health():
    ok = os.path.exists(MODEL_PATH)
    return {"status": "ok" if ok else "degraded", "model_loaded": ok}


@app.post("/predict")
def predict(tx: Transaction):
    proba = float(get_model().predict_proba(pd.DataFrame([tx.model_dump()]))[0, 1])
    pred = int(proba >= 0.5)
    return {
        "prediction": pred,
        "label": "Fraudulent" if pred == 1 else "Legitimate",
        "fraud_probability": round(proba, 6),
    }
