from functools import lru_cache

import joblib
import pandas as pd

from src.clustering.features import INPUT_FEATURES, add_derived_columns
from src.data.loader import PROJECT_ROOT

ARTIFACT = PROJECT_ROOT / "artifacts" / "clustering_model.joblib"


DESCRIPTIONS = {"lead_time": ("books far ahead", "books late"),
                "adr": ("higher price", "lower price"),
                "adults": ("more adults", "fewer adults"),
                "has_children": ("more families with children", "fewer children"),
                "total_nights": ("longer stays", "shorter stays")}


@lru_cache(maxsize=1)   
def load_model():
    if not ARTIFACT.is_file():
        raise FileNotFoundError(f"{ARTIFACT} not found. Run: python main.py cluster --model-only")
    return joblib.load(ARTIFACT)


def describe_segments(profiles):
    
    descriptions = {}
    weights = profiles["bookings"] / profiles["bookings"].sum()
    for _, row in profiles.iterrows():
        words = []
        for col, (more, less) in DESCRIPTIONS.items():
            average = (profiles[col] * weights).sum()
            if row[col] >= 1.15 * average:
                words.append(more)
            elif row[col] <= 0.85 * average:
                words.append(less)
        descriptions[int(row["cluster"])] = ", ".join(words) if words else "close to the average booking"
    return descriptions


def assign_segment(bookings):
    
    pipe = load_model()
    X = pd.DataFrame([bookings]) if isinstance(bookings, dict) else pd.DataFrame(bookings)
    X = add_derived_columns(X)[INPUT_FEATURES]
    distances = pipe.transform(X)    
    return pd.DataFrame({"segment": distances.argmin(axis=1),
                         "distance_to_centre": distances.min(axis=1).round(3)})