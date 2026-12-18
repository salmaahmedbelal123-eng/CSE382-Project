
import json
from functools import lru_cache

import joblib
import pandas as pd

from src.data.loader import PROJECT_ROOT

INFO = PROJECT_ROOT / "outputs" / "regression" / "final_model.json"


@lru_cache(maxsize=1)
def load_model():
    if not INFO.is_file():
        raise FileNotFoundError(f"{INFO} not found. Run: python -m src.regression.evaluate")
    with open(INFO) as f:
        info = json.load(f)
    artifact = PROJECT_ROOT / info["artifact"]
    if not artifact.is_file():
        raise FileNotFoundError(f"{artifact} not found. Run the regression training scripts first.")
    return joblib.load(artifact), info


def predict_adr(bookings):
    pipe, info = load_model()
    X = pd.DataFrame([bookings]) if isinstance(bookings, dict) else pd.DataFrame(bookings)
    missing = [c for c in info["input_columns"] if c not in X.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    predictions = pipe.predict(X[info["input_columns"]]).astype(float)
    return pd.DataFrame({"predicted_adr": predictions.round(2)})

