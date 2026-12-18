
import time

import joblib
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.tree import DecisionTreeRegressor

from src.regression.common import (ARTIFACTS_DIR, SCORING, SEED, best_cv_scores, cv_summary,
                                   eval_metrics, load_regression_data, make_pipeline, save_results)
SEARCH_SPACE = {
    "model__max_depth": [5, 10, 15, 20, 25, 30, None],
    "model__min_samples_split": [2, 5, 10, 20, 50],
    "model__min_samples_leaf": [1, 2, 5, 10, 20],
    "model__max_features": [None, "sqrt", "log2", 0.8],
    "model__ccp_alpha": [0.0, 0.001, 0.01, 0.1],
}


def main():
    X_train, y_train, X_val, y_val = load_regression_data()

    # 1. baseline model
    baseline = make_pipeline(X_train, DecisionTreeRegressor(random_state=SEED))
    start = time.time()
    cv = cross_validate(baseline, X_train, y_train, cv=5, scoring=SCORING, n_jobs=-1)
    baseline.fit(X_train, y_train)
    baseline_results = {"cv": cv_summary(cv),
                        "val": eval_metrics(y_val, baseline.predict(X_val)),
                        "train_time_sec": round(time.time() - start, 2)}

    # 2. tuned model
    search = RandomizedSearchCV(make_pipeline(X_train, DecisionTreeRegressor(random_state=SEED)),
                                SEARCH_SPACE, n_iter=30, cv=5, scoring=SCORING, refit="rmse",
                                random_state=SEED, n_jobs=-1)
    start = time.time()
    search.fit(X_train, y_train)
    tuned = search.best_estimator_
    tuned_results = {"best_params": search.best_params_,
                     "cv": best_cv_scores(search),
                     "val": eval_metrics(y_val, tuned.predict(X_val)),
                     "tuning_time_sec": round(time.time() - start, 2)}

    # 3. save the tuned pipeline and the results
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(tuned, ARTIFACTS_DIR / "dt_regressor_tuned.joblib")
    save_results("decision_tree_results.json", {
        "model": "DecisionTreeRegressor",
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


