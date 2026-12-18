import time

import joblib
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor

from src.regression.common import (ARTIFACTS_DIR, SCORING, best_cv_scores, cv_summary, eval_metrics,
                                   load_regression_data, make_pipeline, save_results)

SEARCH_SPACE = {
    "model__n_neighbors": [3, 5, 7, 11, 15, 21, 31, 51],
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2],
}


def main():
    X_train, y_train, X_val, y_val = load_regression_data()

    baseline = make_pipeline(X_train, KNeighborsRegressor())
    start = time.time()
    cv = cross_validate(baseline, X_train, y_train, cv=5, scoring=SCORING, n_jobs=-1)
    baseline.fit(X_train, y_train)
    baseline_results = {"cv": cv_summary(cv),
                        "val": eval_metrics(y_val, baseline.predict(X_val)),
                        "train_time_sec": round(time.time() - start, 2)}

    search = GridSearchCV(make_pipeline(X_train, KNeighborsRegressor()), SEARCH_SPACE, cv=5,
                          scoring=SCORING, refit="rmse", n_jobs=-1)
    start = time.time()
    search.fit(X_train, y_train)
    tuned = search.best_estimator_
    tuned_results = {"best_params": search.best_params_,
                     "cv": best_cv_scores(search),
                     "val": eval_metrics(y_val, tuned.predict(X_val)),
                     "tuning_time_sec": round(time.time() - start, 2)}

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(tuned, ARTIFACTS_DIR / "knn_regressor_tuned.joblib")
    save_results("knn_results.json", {
        "model": "KNeighborsRegressor",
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
