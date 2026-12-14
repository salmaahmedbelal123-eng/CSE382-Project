"""Shared preprocessing for the hotel project (regression, PCA, K-NN, ...).

This file holds three things:
1. The column decisions the team agreed on (prediction point = booking time).
2. split_columns(): sorts the remaining columns into numeric / text / Agent columns.
3. build_preprocessor(): the recipe that turns them into a dense numeric matrix
   (fill gaps, scale numbers, one-hot encode text, pass the Agent_* columns through).

The processed CSVs already contain the Agent one-hot columns (Agent_*) and imputed
Children / Country values (see notebooks/02_eda.ipynb), so Agent is NOT encoded again.
Fit the preprocessor on TRAIN only, inside a sklearn Pipeline.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_ADR = "ADR"

# Columns that describe how a booking ENDED: never allowed as inputs.
OUTCOME_COLS = ["IsCanceled", "ReservationStatus", "ReservationStatusDate"]

# Columns that are NOT known at booking time (agreed by the team, see leakage audit):
NOT_KNOWN_AT_BOOKING = [
    "AssignedRoomType",          # room is assigned at check-in
    "BookingChanges",            # changes accumulate after the booking
    "DaysInWaitingList",         # known only after confirmation
    "RequiredCarParkingSpaces",  # requested later
    "TotalOfSpecialRequests",    # requested later
]

# AGREED for regression (target ADR, prediction point = booking time).
REGRESSION_DROP_COLS = [TARGET_ADR] + OUTCOME_COLS + NOT_KNOWN_AT_BOOKING

# PROPOSAL only for classification (not agreed yet): ADR stays as an input there.
PROPOSED_CLASSIFICATION_DROP_COLS = OUTCOME_COLS + NOT_KNOWN_AT_BOOKING


def split_columns(X):
    """Return (numeric_cols, categorical_cols, agent_cols) for a feature table X."""
    agents = [c for c in X.columns if c.startswith("Agent_")]
    rest = [c for c in X.columns if c not in agents]
    numeric = [c for c in rest if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in rest if c not in numeric]
    return numeric, categorical, agents


def build_preprocessor(numeric_cols, categorical_cols, binary_cols=()):
    """Impute + scale numbers, impute + one-hot text, pass the 0/1 Agent columns through."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="mean")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                 sparse_output=False)),
    ])
    parts = [("num", numeric, list(numeric_cols)),
             ("cat", categorical, list(categorical_cols))]
    if len(binary_cols) > 0:
        parts.append(("binary", "passthrough", list(binary_cols)))
    return ColumnTransformer(parts, verbose_feature_names_out=False)
