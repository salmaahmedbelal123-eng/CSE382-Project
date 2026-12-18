"""Helpers shared by the regression experiments (K-NN, PCA comparison).

Loads train/val ONLY. The test set (test.csv) is never opened here.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.features.pca import make_pca
from src.preprocessing.feature_matrix import (REGRESSION_DROP_COLS, TARGET_ADR,
                                              build_preprocessor, split_columns)


ROOT_DIR = Path(__file__).resolve().parents[2]
SEED = 42

# Same four metrics as decision_tree.py, so all regression models are compared fairly.
SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def load_regression_data():
    """Return X_train, y_train, X_val, y_val using the team-agreed column list."""
    data_dir = ROOT_DIR / "data" / "processed"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    X_train = train_df.drop(columns=REGRESSION_DROP_COLS)
    X_val = val_df.drop(columns=REGRESSION_DROP_COLS)
    assert TARGET_ADR not in X_train.columns, "target ADR must never be an input"
    return X_train, train_df[TARGET_ADR], X_val, val_df[TARGET_ADR]


def eval_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)), "R2": float(r2_score(y_true, y_pred))}


def cv_summary(cv_result):
    """Average the 5 folds of sklearn's cross_validate output (flip the negative scores)."""
    return {"MAE": float(-cv_result["test_mae"].mean()), "MSE": float(-cv_result["test_mse"].mean()),
            "RMSE": float(-cv_result["test_rmse"].mean()), "R2": float(cv_result["test_r2"].mean())}


def make_pipeline(X_train, model, n_components=None):
    """prep -> (optional PCA) -> model. Everything is fitted inside the pipeline."""
    numeric, categorical, agents = split_columns(X_train)
    steps = [("prep", build_preprocessor(numeric, categorical, agents))]
    if n_components is not None:
        steps.append(("pca", make_pca(n_components)))
    steps.append(("model", model))
    return Pipeline(steps)


