
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.data.loader import PROJECT_ROOT
from src.preprocessing.feature_matrix import (REGRESSION_DROP_COLS, TARGET_ADR, build_preprocessor,
                                              split_columns)

SEED = 42
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "outputs" / "regression"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

def load_regression_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    X_train = train.drop(columns=REGRESSION_DROP_COLS)
    X_val = val.drop(columns=REGRESSION_DROP_COLS)
    return X_train, train[TARGET_ADR], X_val, val[TARGET_ADR]

def load_regression_test():
    test = pd.read_csv(DATA_DIR / "test.csv")
    return test.drop(columns=REGRESSION_DROP_COLS), test[TARGET_ADR]


def make_pipeline(X_train, model, n_components=None):
    """preprocessing -> (PCA if n_components is given) -> model"""
    numeric_cols, text_cols, agent_cols = split_columns(X_train)
    steps = [("prep", build_preprocessor(numeric_cols, text_cols, agent_cols))]
    if n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)


def eval_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)), "R2": float(r2_score(y_true, y_pred))}


def cv_summary(cv_result):
    return {"MAE": float(-cv_result["test_mae"].mean()), "MSE": float(-cv_result["test_mse"].mean()),
            "RMSE": float(-cv_result["test_rmse"].mean()), "R2": float(cv_result["test_r2"].mean())}

def best_cv_scores(search):
    res, i = search.cv_results_, search.best_index_
    return {"MAE": float(-res["mean_test_mae"][i]), "MSE": float(-res["mean_test_mse"][i]),
            "RMSE": float(-res["mean_test_rmse"][i]), "R2": float(res["mean_test_r2"][i])}



def save_results(filename, results):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / filename, "w") as f:
        json.dump(results, f, indent=2)



