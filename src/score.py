"""FastAPI scoring service for the fraud-detection pipeline.

Loads the model referenced by features.MODEL_PATH (MODEL_PATH env var; the
container sets it to /app/models/model.pkl) and exposes:
    GET  /health   -> {"status": "ok", "model_loaded": true}
    POST /predict  -> label + fraud probability for one transaction

Preprocessing lives in the loaded sklearn Pipeline, so the request body
carries only the six raw fields the model consumes.
"""

import os

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import MODEL_PATH, predict_one, row_from_fields

app = FastAPI(title="Fraud Detection Scoring API", version="1.0.0")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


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
    row = row_from_fields(
        tx.type, tx.amount, tx.oldbalanceOrg, tx.newbalanceOrig,
        tx.oldbalanceDest, tx.newbalanceDest,
    )
    pred, proba = predict_one(get_model(), row)
    return {
        "prediction": pred,
        "label": "Fraudulent" if pred == 1 else "Legitimate",
        "fraud_probability": round(proba, 6),
    }
