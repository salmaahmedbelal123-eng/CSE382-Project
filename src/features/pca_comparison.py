import time

import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from src.data.loader import PROJECT_ROOT
from src.regression.common import (SCORING, SEED, cv_summary, eval_metrics, load_regression_data,
                                   make_pipeline)

OUT_DIR = PROJECT_ROOT / "outputs" / "pca"


def main():
    summary = pd.read_csv(OUT_DIR / "pca_summary.csv")
    row = summary[summary["task"] == "regression"].iloc[0]
    k90, k95 = int(row["k_90pct"]), int(row["k_95pct"])

    X_train, y_train, X_val, y_val = load_regression_data()
    feature_options = [("original features", None),
                       (f"PCA k={k90} (90% variance)", k90),
                       (f"PCA k={k95} (95% variance)", k95)]

    rows = []
    for model_name in ["K-NN regressor", "Decision tree regressor"]:
        for features, k in feature_options:
            if model_name == "K-NN regressor":
                model = KNeighborsRegressor()
            else:
                model = DecisionTreeRegressor(random_state=SEED)
            pipe = make_pipeline(X_train, model, n_components=k)

            start = time.time()
            cv = cross_validate(pipe, X_train, y_train, cv=5, scoring=SCORING, n_jobs=-1)
            pipe.fit(X_train, y_train)
            seconds = round(time.time() - start, 1)

            cv_scores = cv_summary(cv)
            val_scores = eval_metrics(y_val, pipe.predict(X_val))
            rows.append({"model": model_name, "features": features,
                         "cv_RMSE": cv_scores["RMSE"], "cv_MAE": cv_scores["MAE"], "cv_R2": cv_scores["R2"],
                         "val_RMSE": val_scores["RMSE"], "val_MAE": val_scores["MAE"],
                         "val_R2": val_scores["R2"], "time_sec": seconds})
            print(f"{model_name:25s} {features:28s} val RMSE {val_scores['RMSE']:.2f}")

    pd.DataFrame(rows).to_csv(OUT_DIR / "regression_pca_comparison.csv", index=False)


if __name__ == "__main__":
    main()
