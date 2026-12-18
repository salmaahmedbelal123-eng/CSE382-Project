import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET_ADR = "ADR"
TARGET_CANCEL = "IsCanceled"

OUTCOME_COLS = ["IsCanceled", "ReservationStatus", "ReservationStatusDate"]

NOT_KNOWN_AT_BOOKING = [
    "AssignedRoomType",
    "BookingChanges",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "DaysInWaitingList",
]

REGRESSION_DROP_COLS = [TARGET_ADR] + OUTCOME_COLS + NOT_KNOWN_AT_BOOKING
CLASSIFICATION_DROP_COLS = OUTCOME_COLS + NOT_KNOWN_AT_BOOKING


def clean_agent(a):
    
    if pd.isna(a) or str(a).strip() == "NULL":
        return "NoAgent"
    return str(int(float(a)))


def agent_to_category(X):
    
    return pd.DataFrame(X).apply(lambda col: col.map(clean_agent)).astype(str)


def split_columns(X):
    
    agent_cols = [c for c in X.columns if c == "Agent"]
    numeric_cols = [c for c in X.columns if c != "Agent" and pd.api.types.is_numeric_dtype(X[c])]
    text_cols = [c for c in X.columns if c != "Agent" and c not in numeric_cols]
    return numeric_cols, text_cols, agent_cols


def build_preprocessor(numeric_cols, text_cols, agent_cols):
    
    numbers = Pipeline([("fill", SimpleImputer(strategy="mean")),
                        ("scale", StandardScaler())])
    texts = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                               sparse_output=False))])
    agent = Pipeline([("to_text", FunctionTransformer(agent_to_category, feature_names_out="one-to-one")),
                      ("onehot", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                               sparse_output=False))])
    parts = [("num", numbers, numeric_cols), ("cat", texts, text_cols)]
    if agent_cols:
        parts.append(("agent", agent, agent_cols))
    return ColumnTransformer(parts, verbose_feature_names_out=False)
