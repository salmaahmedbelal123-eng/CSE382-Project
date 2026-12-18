"""Predict if a new booking will be canceled, using the saved pipeline (no retraining).

    from src.inference.classification import predict_cancellation
    predict_cancellation({"LeadTime": 120, "ArrivalDateYear": 2017, ...})

The pipeline is created by `python -m src.classification.finalize`.
"""
import json
from functools import lru_cache

import joblib
import pandas as pd

from src.data.loader import PROJECT_ROOT

ARTIFACT = PROJECT_ROOT / "artifacts" / "classification_model.joblib"
INFO = PROJECT_ROOT / "outputs" / "classification" / "final_model.json"


@lru_cache(maxsize=1)   # load the model only once, not on every prediction
def load_model():
    if not ARTIFACT.is_file():
        raise FileNotFoundError(f"{ARTIFACT} not found. Run: python -m src.classification.finalize")
    with open(INFO) as f:
        info = json.load(f)
    return joblib.load(ARTIFACT), info


def predict_cancellation(bookings):
    """bookings: one dict or a DataFrame with the input columns listed in final_model.json."""
    pipe, info = load_model()
    X = pd.DataFrame([bookings]) if isinstance(bookings, dict) else pd.DataFrame(bookings)
    missing = [c for c in info["input_columns"] if c not in X.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    proba = pipe.predict_proba(X[info["input_columns"]])[:, 1]
    canceled = proba >= info["decision_threshold"]
    return pd.DataFrame({
        "cancel_probability": proba.round(4),
        "prediction": canceled.astype(int),
        "label": ["Canceled" if c else "Not canceled" for c in canceled],
    })
