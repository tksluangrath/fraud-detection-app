"""Shared feature schema and helpers for the fraud-detection pipeline.

Single source of truth imported by train.py (training) and score.py (FastAPI
serving), so the feature schema and the preprocessing pipeline can never
silently drift between training and serving.
"""

from __future__ import annotations

import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --- Schema -----------------------------------------------------------------
NUMERIC = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
CATEGORICAL = ["type"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "isFraud"

# Model file location. Overridable via MODEL_PATH (the container sets it to
# /app/models/model.pkl). Defaults to the repo's models/model.pkl.
_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "model.pkl")
MODEL_PATH = os.environ.get("MODEL_PATH", _DEFAULT)


def build_pipeline() -> Pipeline:
    """The exact pipeline used in training and serving."""
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    return Pipeline([("prep", pre), ("clf", clf)])


def row_from_fields(
    type: str,
    amount: float,
    oldbalanceOrg: float,
    newbalanceOrig: float,
    oldbalanceDest: float,
    newbalanceDest: float,
) -> pd.DataFrame:
    """Build the one-row DataFrame the pipeline expects from raw fields."""
    return pd.DataFrame([{
        "type": type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
    }])


def predict_one(model, row: pd.DataFrame) -> tuple[int, float]:
    """Return (prediction, fraud_probability) for a one-row frame."""
    proba = float(model.predict_proba(row)[0, 1])
    return int(proba >= 0.5), proba
