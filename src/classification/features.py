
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
    
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    y = df[TARGET]
    X = df.drop(columns=CLASSIFICATION_DROP_COLS)  
    return X, y


def build_preprocessor(X):
   
    other = X.drop(columns=["Agent"])        
    num_cols = other.select_dtypes(include="number").columns.tolist()
    cat_cols = other.select_dtypes(exclude="number").columns.tolist()

    numbers = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),  
        ("scale", StandardScaler()),
    ])
    texts = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),   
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

    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])
