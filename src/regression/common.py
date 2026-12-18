import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.features.pca import make_pca
from src.preprocessing.feature_matrix import (REGRESSION_DROP_COLS, TARGET_ADR,
                                              build_preprocessor, split_columns)

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
OUT_DIR = ROOT_DIR / "outputs" / "regression"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42

SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def load_regression_data():
    data_dir = ROOT_DIR / "data" / "processed"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    X_train = train_df.drop(columns=REGRESSION_DROP_COLS)
    X_val = val_df.drop(columns=REGRESSION_DROP_COLS)
    assert TARGET_ADR not in X_train.columns, "target ADR must never be an input"
    return X_train, train_df[TARGET_ADR], X_val, val_df[TARGET_ADR]


def load_regression_test():
    data_dir = ROOT_DIR / "data" / "processed"
    test_df = pd.read_csv(data_dir / "test.csv")
    X_test = test_df.drop(columns=REGRESSION_DROP_COLS)
    assert TARGET_ADR not in X_test.columns, "target ADR must never be an input"
    return X_test, test_df[TARGET_ADR]


def eval_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)), "R2": float(r2_score(y_true, y_pred))}


def cv_summary(cv_result):
    return {"MAE": float(-cv_result["test_mae"].mean()), "MSE": float(-cv_result["test_mse"].mean()),
            "RMSE": float(-cv_result["test_rmse"].mean()), "R2": float(cv_result["test_r2"].mean())}


def best_cv_scores(search):
    i = search.best_index_
    res = search.cv_results_
    return {
        "MAE": float(-res["mean_test_mae"][i]),
        "MSE": float(-res["mean_test_mse"][i]),
        "RMSE": float(-res["mean_test_rmse"][i]),
        "R2": float(res["mean_test_r2"][i]),
    }


def save_results(filename, data):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def make_pipeline(X_train, model, n_components=None):
    numeric, categorical, agents = split_columns(X_train)
    steps = [("prep", build_preprocessor(numeric, categorical, agents))]
    if n_components is not None:
        steps.append(("pca", make_pca(n_components)))
    steps.append(("model", model))
    return Pipeline(steps)

