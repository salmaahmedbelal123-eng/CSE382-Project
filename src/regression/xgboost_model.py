
import time

import joblib
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from xgboost import XGBRegressor

from src.regression.common import (ARTIFACTS_DIR, SCORING, SEED, best_cv_scores, cv_summary,
                                   eval_metrics, load_regression_data, make_pipeline, save_results)

SEARCH_SPACE = {
    "model__n_estimators": [200, 400, 600, 800],
    "model__learning_rate": [0.03, 0.05, 0.1, 0.15],
    "model__max_depth": [4, 6, 8, 10],
    "model__min_child_weight": [1, 3, 5, 10],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__reg_alpha": [0.0, 0.1, 1.0],
    "model__reg_lambda": [1.0, 2.0, 5.0],
}


def new_model():
    # n_jobs=1 because the CV folds already run in parallel
    return XGBRegressor(random_state=SEED, tree_method="hist", n_jobs=1)


def main():
    X_train, y_train, X_val, y_val = load_regression_data()

    # 1. baseline model
    baseline = make_pipeline(X_train, new_model())
    start = time.time()
    cv = cross_validate(baseline, X_train, y_train, cv=5, scoring=SCORING, n_jobs=-1)
    baseline.fit(X_train, y_train)
    baseline_results = {"cv": cv_summary(cv),
                        "val": eval_metrics(y_val, baseline.predict(X_val)),
                        "train_time_sec": round(time.time() - start, 2)}

    # 2. tuned model
    search = RandomizedSearchCV(make_pipeline(X_train, new_model()), SEARCH_SPACE, n_iter=25, cv=5,
                                scoring=SCORING, refit="rmse", random_state=SEED, n_jobs=-1)
    start = time.time()
    search.fit(X_train, y_train)
    tuned = search.best_estimator_
    tuned_results = {"best_params": search.best_params_,
                     "cv": best_cv_scores(search),
                     "val": eval_metrics(y_val, tuned.predict(X_val)),
                     "tuning_time_sec": round(time.time() - start, 2)}

    # 3. save the tuned pipeline and the results
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(tuned, ARTIFACTS_DIR / "xgb_regressor_tuned.joblib")
    save_results("xgboost_results.json", {
        "model": "XGBRegressor",
        "search_space": SEARCH_SPACE,
        "optimization_metric": "RMSE (5-fold CV on train)",
        "baseline": baseline_results,
        "tuned": tuned_results,
    })
    print("Baseline val:", baseline_results["val"])
    print("Tuned val:   ", tuned_results["val"])
    print("Best params: ", search.best_params_)


if __name__ == "__main__":
    main()



