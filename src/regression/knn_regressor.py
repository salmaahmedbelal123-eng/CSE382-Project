"""K-NN regressor for ADR: baseline (default settings) and tuned (grid search).

From the repo root:
    python src/regression/knn_regressor.py --quick     # small grid, to time it first
    python src/regression/knn_regressor.py             # full grid

Protocol (same as decision_tree.py): 5-fold CV on train for model selection,
validation set for a second check, test set untouched.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
from src.preprocessing.feature_matrix import REGRESSION_DROP_COLS
from src.regression.common import (SCORING, cv_summary, eval_metrics, load_regression_data,
                                   make_pipeline)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
OUTPUTS_DIR = ROOT_DIR / "outputs"
ARTIFACTS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# The "model__" prefix means "the setting of the pipeline step called model".
FULL_GRID = {
    "model__n_neighbors": [3, 5, 7, 11, 15, 21, 31, 51],
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2],           # 1 = Manhattan distance, 2 = Euclidean distance
}
QUICK_GRID = {
    "model__n_neighbors": [5, 15, 31],
    "model__weights": ["uniform", "distance"],
    "model__p": [2],
}


def plain(value):
    """Turn numpy numbers into normal Python numbers so json can save them."""
    return value.item() if hasattr(value, "item") else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="use a small grid (faster)")
    args = parser.parse_args()
    grid = QUICK_GRID if args.quick else FULL_GRID

    X_train, y_train, X_val, y_val = load_regression_data()
    print(f"train: {X_train.shape}  val: {X_val.shape}  (test set not loaded)")

    # ---------- 1. baseline: default settings ----------
    baseline_pipe = make_pipeline(X_train, KNeighborsRegressor())
    t0 = time.perf_counter()
    cv_base = cross_validate(baseline_pipe, X_train, y_train, cv=5, scoring=SCORING, n_jobs=-1)
    baseline_pipe.fit(X_train, y_train)
    base_time = time.perf_counter() - t0
    baseline_results = {
        "cv": cv_summary(cv_base),
        "val": eval_metrics(y_val, baseline_pipe.predict(X_val)),
        "train_time_sec": round(base_time, 2),
    }
    print(f"baseline done in {base_time:.1f} s  -> val RMSE {baseline_results['val']['RMSE']:.2f}")

    # ---------- 2. tuned: grid search with 5-fold CV on the training set ----------
    n_combos = len(grid["model__n_neighbors"]) * len(grid["model__weights"]) * len(grid["model__p"])
    print(f"tuning: {n_combos} combinations x 5 folds = {n_combos * 5} fits ...")
    search = GridSearchCV(
        estimator=make_pipeline(X_train, KNeighborsRegressor()),
        param_grid=grid,
        cv=5,
        scoring=SCORING,
        refit="rmse",            # pick the best combination by RMSE
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    tune_time = time.perf_counter() - t0
    best_pipe = search.best_estimator_

    res = search.cv_results_
    b = search.best_index_
    tuned_results = {
        "best_params": {k: plain(v) for k, v in search.best_params_.items()},
        "cv": {"MAE": float(-res["mean_test_mae"][b]), "MSE": float(-res["mean_test_mse"][b]),
               "RMSE": float(-res["mean_test_rmse"][b]), "R2": float(res["mean_test_r2"][b])},
        "val": eval_metrics(y_val, best_pipe.predict(X_val)),
        "tuning_time_sec": round(tune_time, 2),
    }
    print(f"tuning done in {tune_time:.1f} s  best: {tuned_results['best_params']}")
    print(f"tuned val RMSE {tuned_results['val']['RMSE']:.2f}")

    # ---------- 3. save artifacts and results ----------
    joblib.dump(baseline_pipe, ARTIFACTS_DIR / "knn_regressor_baseline.joblib")
    joblib.dump(best_pipe, ARTIFACTS_DIR / "knn_regressor_tuned.joblib")

    summary = {
        "model": "KNeighborsRegressor",
        "prediction_point": "booking time",
        "dropped_columns": REGRESSION_DROP_COLS,
        "n_input_features": int(X_train.shape[1]),
        "search_space": grid,
        "optimization_metric": "neg_root_mean_squared_error",
        "baseline": baseline_results,
        "tuned": tuned_results,
    }
    with open(OUTPUTS_DIR / "knn_regression_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    table = pd.DataFrame({
        "n_neighbors": res["param_model__n_neighbors"],
        "weights": res["param_model__weights"],
        "p": res["param_model__p"],
        "cv_RMSE": -res["mean_test_rmse"],
        "cv_MAE": -res["mean_test_mae"],
        "cv_R2": res["mean_test_r2"],
        "rank_by_rmse": res["rank_test_rmse"],
    }).sort_values("rank_by_rmse")
    table.to_csv(OUTPUTS_DIR / "knn_grid_results.csv", index=False)
    print(table.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
