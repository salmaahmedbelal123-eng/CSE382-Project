import time
import json
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
OUTPUTS_DIR = ROOT_DIR / "outputs"
ARTIFACTS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

train_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "train.csv")
val_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "val.csv")

TARGET = "ADR"
DROP_COLS = [
    c for c in ["ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType",
                "BookingChanges",   "DaysInWaitingList","RequiredCarParkingSpaces",  "TotalOfSpecialRequests" ]
    if c in train_df.columns
]

X_train = train_df.drop(columns=DROP_COLS)
y_train = train_df[TARGET]
X_val = val_df.drop(columns=[c for c in DROP_COLS if c in val_df.columns])
y_val = val_df[TARGET]

categorical_cols = list(X_train.select_dtypes(exclude="number").columns)
numeric_cols = list(X_train.select_dtypes(include="number").columns)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ]
)

scoring = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

def eval_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }

# 1. Baseline XGBoost
baseline_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(
        random_state=42,
        tree_method="hist",
        n_jobs=1,
    )),
])

t0 = time.perf_counter()
cv_base = cross_validate(baseline_pipe, X_train, y_train, cv=5, scoring=scoring, n_jobs=-1)
baseline_pipe.fit(X_train, y_train)
base_time = time.perf_counter() - t0

baseline_results = {
    "cv": {
        "MAE": float(-cv_base["test_mae"].mean()),
        "MSE": float(-cv_base["test_mse"].mean()),
        "RMSE": float(-cv_base["test_rmse"].mean()),
        "R2": float(cv_base["test_r2"].mean()),
    },
    "val": eval_metrics(y_val, baseline_pipe.predict(X_val)),
    "train_time_sec": round(base_time, 2),
}

# 2. Tuned XGBoost
param_dist = {
    "model__n_estimators": [200, 400, 600, 800],
    "model__learning_rate": [0.03, 0.05, 0.1, 0.15],
    "model__max_depth": [4, 6, 8, 10],
    "model__min_child_weight": [1, 3, 5, 10],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__reg_alpha": [0.0, 0.1, 1.0],
    "model__reg_lambda": [1.0, 2.0, 5.0],
}

search = RandomizedSearchCV(
    estimator=Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(
            random_state=42,
            tree_method="hist",
            n_jobs=1,
        )),
    ]),
    param_distributions=param_dist,
    n_iter=25,
    cv=5,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
    refit=True,
)

t0 = time.perf_counter()
search.fit(X_train, y_train)
tune_time = time.perf_counter() - t0

best_pipe = search.best_estimator_
cv_tuned = cross_validate(best_pipe, X_train, y_train, cv=5, scoring=scoring, n_jobs=-1)

tuned_results = {
    "best_params": search.best_params_,
    "cv": {
        "MAE": float(-cv_tuned["test_mae"].mean()),
        "MSE": float(-cv_tuned["test_mse"].mean()),
        "RMSE": float(-cv_tuned["test_rmse"].mean()),
        "R2": float(cv_tuned["test_r2"].mean()),
    },
    "val": eval_metrics(y_val, best_pipe.predict(X_val)),
    "tuning_time_sec": round(tune_time, 2),
}

joblib.dump(baseline_pipe, ARTIFACTS_DIR / "xgb_regressor_baseline.joblib")
joblib.dump(best_pipe, ARTIFACTS_DIR / "xgb_regressor_tuned.joblib")

summary = {
    "model": "XGBRegressor",
    "search_space": param_dist,
    "optimization_metric": "neg_root_mean_squared_error",
    "baseline": baseline_results,
    "tuned": tuned_results,
}

with open(OUTPUTS_DIR / "xgb_regression_results.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))



