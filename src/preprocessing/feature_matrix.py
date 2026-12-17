"""Shared preprocessing for the hotel project (classification, regression, PCA, K-NN, LDA, ...).

This file is the ONE place that holds:
1. The column decisions the team agreed on (prediction point = booking time).
2. The Agent rule: agent IDs are categories, a missing agent is its own category "NoAgent".
3. split_columns(): sorts the remaining columns into numeric / text / Agent columns.
4. build_preprocessor(): the recipe that turns them into a dense numeric matrix
   (fill gaps, scale numbers, one-hot encode text, one-hot encode Agent).

The processed CSVs (data/processed/*.csv) contain the raw cleaned columns: a single "Agent"
column with numeric IDs and missing values. Agent is an ID, not a quantity, so it must NOT
be scaled as a number: it is turned into text categories and one-hot encoded.
Fit the preprocessor on TRAIN only, inside a sklearn Pipeline.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET_ADR = "ADR"
TARGET_CANCEL = "IsCanceled"
AGENT_COL = "Agent"

# Columns that describe how a booking ENDED: never allowed as inputs.
OUTCOME_COLS = ["IsCanceled", "ReservationStatus", "ReservationStatusDate"]

# Columns that are NOT known at booking time (see docs/leakage_audit.md):
NOT_KNOWN_AT_BOOKING = [
    "AssignedRoomType",          # room is assigned at check-in
    "BookingChanges",            # changes accumulate after the booking
    "RequiredCarParkingSpaces",  # requested later
    "TotalOfSpecialRequests",    # requested later
    "DaysInWaitingList",         # days waited BEFORE confirmation: unknown when the booking is made
]

# The SAME timing rule applies to every task; only the target differs.
# Regression (target ADR, prediction point = booking time).
REGRESSION_DROP_COLS = [TARGET_ADR] + OUTCOME_COLS + NOT_KNOWN_AT_BOOKING

# Classification (target IsCanceled). ADR stays as an input. Used by src/classification/features.py.
CLASSIFICATION_DROP_COLS = OUTCOME_COLS + NOT_KNOWN_AT_BOOKING


def clean_agent(a):
    """Missing agent = booking made without an agent -> its own category 'NoAgent'."""
    if pd.isna(a) or str(a).strip() == "NULL":
        return "NoAgent"
    return str(int(float(a)))


def agent_to_category(X):
    """Pipeline step: agent IDs -> text categories ("9", "14", "NoAgent").

    A fixed rule (nothing is learned), applied the same way to training data and new bookings.
    """
    return pd.DataFrame(X).apply(lambda col: col.map(clean_agent)).astype(str)


def split_columns(X):
    """Return (numeric_cols, categorical_cols, agent_cols) for a feature table X."""
    agents = [c for c in X.columns if c == AGENT_COL]
    rest = [c for c in X.columns if c not in agents]
    numeric = [c for c in rest if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in rest if c not in numeric]
    return numeric, categorical, agents


def build_preprocessor(numeric_cols, categorical_cols, agent_cols=()):
    """Impute + scale numbers, impute + one-hot text, Agent -> category -> one-hot."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="mean")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                 sparse_output=False)),
    ])
    parts = [("num", numeric, list(numeric_cols)),
             ("cat", categorical, list(categorical_cols))]
    if len(agent_cols) > 0:
        agent = Pipeline([
            ("to_category", FunctionTransformer(agent_to_category, feature_names_out="one-to-one")),
            ("onehot", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                     sparse_output=False)),
        ])
        parts.append(("agent", agent, list(agent_cols)))
    return ColumnTransformer(parts, verbose_feature_names_out=False)
