"""Load the data and build the preprocessing for the classification task (IsCanceled).

Prediction point: the moment the booking is made, so the columns that are only known
later are dropped (the list is in src/preprocessing/feature_matrix.py).
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data.loader import PROJECT_ROOT as ROOT
from src.preprocessing.feature_matrix import CLASSIFICATION_DROP_COLS, agent_to_category

DATA_DIR = ROOT / "data" / "processed"
TARGET = "IsCanceled"


def load_split(name):
    """Read data/processed/<name>.csv and return X (inputs) and y (IsCanceled)."""
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    y = df[TARGET]
    X = df.drop(columns=CLASSIFICATION_DROP_COLS)   # this list already includes the target
    return X, y


def build_preprocessor(X):
    """Fill missing values, scale the numbers, one-hot encode the text columns and Agent.

    Nothing is learned here yet. It learns inside pipeline.fit(), on the training rows only.
    """
    other = X.drop(columns=["Agent"])          # Agent has its own part below
    num_cols = other.select_dtypes(include="number").columns.tolist()
    cat_cols = other.select_dtypes(exclude="number").columns.tolist()

    numbers = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),   # e.g. Children -> 0
        ("scale", StandardScaler()),
    ])
    texts = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),   # e.g. Country -> PRT
        # categories with less than 1% of the rows go into one "infrequent" column,
        # and a new category we never saw also goes there instead of crashing
        ("onehot", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                 sparse_output=False)),
    ])
    agent = Pipeline([
        ("to_text", FunctionTransformer(agent_to_category, feature_names_out="one-to-one")),
        ("onehot", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                 sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numbers, num_cols),
        ("cat", texts, cat_cols),
        ("agent", agent, ["Agent"]),
    ])


def build_pipeline(model, X):
    """preprocessing -> model in one object"""
    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])
