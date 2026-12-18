"""Clustering: which columns we use and how we prepare them.

Analysis point: the moment the booking is made. Clustering is unsupervised, so no target
is used to build the clusters or to choose their settings.

Inputs (all known when the booking is made):
    numbers   LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, ADR
    text      Meal, DistributionChannel, ReservedRoomType
    0/1       HasChildren (Children + Babies > 0), IsRepeatedGuest, has_company

Preparation: numbers -> median fill + StandardScaler, text -> most frequent fill + one-hot,
0/1 columns -> most frequent fill only (already 0/1). After that PCA keeps 90% of the variance.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.loader import PROJECT_ROOT as ROOT
from src.preprocessing.feature_matrix import NOT_KNOWN_AT_BOOKING, OUTCOME_COLS

RANDOM_STATE = 42
SAMPLE_SIZE = 10_000        # sample used for scoring, and for training Agglomerative and DBSCAN
VARIANCE_TARGET = 0.90      # PCA keeps enough components for 90% of the variance

num_cols = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "ADR"]
cat_cols = ["Meal", "DistributionChannel", "ReservedRoomType"]
bool_cols = ["HasChildren", "IsRepeatedGuest", "has_company"]
INPUT_FEATURES = num_cols + cat_cols + bool_cols

# columns we did not use and why (also shown in the app)
DROP_REASONS = {
    "IsCanceled": "final outcome (direct leakage); only used to describe the clusters afterwards",
    "ReservationStatus": "final outcome (direct leakage)",
    "ReservationStatusDate": "date of the final outcome (direct leakage)",
    "AssignedRoomType": "decided at check-in, after the booking",
    "BookingChanges": "counted until check-in or cancellation (future information)",
    "DaysInWaitingList": "only known after the booking is confirmed",
    "RequiredCarParkingSpaces": "final count, mostly recorded for guests who arrive; describe only",
    "TotalOfSpecialRequests": "final count, grows until arrival; describe only",
    "Country": "flagged in the leakage audit (may be filled in at check-in), about 170 values",
    "Agent": "an ID with about 300 values, not a booking characteristic",
    "ArrivalDateYear": "calendar position, not a type of customer",
    "ArrivalDateMonth": "calendar position, not a type of customer",
    "ArrivalDateWeekNumber": "calendar position, not a type of customer",
    "ArrivalDateDayOfMonth": "calendar position, not a type of customer",
    "MarketSegment": "business label linked to cancellation; describe only",
    "CustomerType": "business label linked to cancellation; describe only",
    "DepositType": "business label linked to cancellation (Non Refund ~99% canceled); describe only",
    "PreviousCancellations": "rare (< 3% non-zero), creates tiny outlier clusters",
    "PreviousBookingsNotCanceled": "rare (< 3% non-zero), creates tiny outlier clusters",
    "Children": "replaced by HasChildren (as a scaled count it dominates the distances)",
    "Babies": "replaced by HasChildren (0.7% non-zero)",
}

# safety check: no leaking column is an input
assert not set(INPUT_FEATURES) & set(OUTCOME_COLS + NOT_KNOWN_AT_BOOKING)


def add_derived_columns(df):
    """Add HasChildren and TotalNights (fixed rules, nothing is learned)."""
    df = df.copy()
    df["HasChildren"] = ((df["Children"].fillna(0) + df["Babies"]) > 0).astype(int)
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    return df


def load_bookings():
    """All 53,040 cleaned bookings (train + val + test). There is no target here, so we use all of them."""
    parts = [pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv") for name in ["test", "train", "val"]]
    return add_derived_columns(pd.concat(parts, ignore_index=True))


def build_preprocessor():
    numbers = Pipeline([("fill", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    texts = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                               sparse_output=False))])
    flags = Pipeline([("fill", SimpleImputer(strategy="most_frequent"))])
    return ColumnTransformer([
        ("num", numbers, num_cols),
        ("cat", texts, cat_cols),
        ("bool", flags, bool_cols),
    ])