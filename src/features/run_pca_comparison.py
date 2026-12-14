"""With vs without PCA for two regression models (K-NN and decision tree).

From the repo root, AFTER run_pca_analysis.py:
    python src/features/run_pca_comparison.py

Controlled experiment: same data, same split, same 5-fold CV, same metrics, same default
hyperparameters. ONLY the feature representation changes (original vs PCA with k components).
PCA is fitted inside the pipeline, on training folds only. The test set is not used.
"""
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
from src.regression.common import (SCORING, SEED, cv_summary, eval_metrics,
                                   load_regression_data, make_pipeline)

OUT = ROOT_DIR / "outputs"

MODELS = {
    "K-NN regressor": lambda: KNeighborsRegressor(),
    "Decision tree regressor": lambda: DecisionTreeRegressor(random_state=SEED),
}


def main():
    summary_path = OUT / "pca_summary.csv"
    if not summary_path.exists():
        sys.exit("Run  python src/features/run_pca_analysis.py  first (it chooses k).")
    row = pd.read_csv(summary_path).query("task == 'regression'").iloc[0]
    k90, k95 = int(row["k_90pct"]), int(row["k_95pct"])

    X_train, y_train, X_val, y_val = load_regression_data()
    representations = [("original features", None),
                       (f"PCA k={k90} (90% variance)", k90),
                       (f"PCA k={k95} (95% variance)", k95)]

    rows = []
    for model_name, make_model in MODELS.items():
        for rep_name, k in representations:
            pipe = make_pipeline(X_train, make_model(), n_components=k)
            t0 = time.perf_counter()
            cv = cross_validate(pipe, X_train, y_train, cv=5, scoring=SCORING, n_jobs=-1)
            pipe.fit(X_train, y_train)
            elapsed = time.perf_counter() - t0
            cvm, val = cv_summary(cv), eval_metrics(y_val, pipe.predict(X_val))
            rows.append({"model": model_name, "features": rep_name,
                         "cv_RMSE": cvm["RMSE"], "cv_MAE": cvm["MAE"], "cv_R2": cvm["R2"],
                         "val_RMSE": val["RMSE"], "val_MAE": val["MAE"], "val_R2": val["R2"],
                         "time_sec": round(elapsed, 1)})
            print(f"{model_name:25s} {rep_name:28s} cv RMSE {cvm['RMSE']:.2f}  "
                  f"val RMSE {val['RMSE']:.2f}  ({elapsed:.1f}s)")

    table = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "pca_comparison_regression.csv", index=False)
    print("\n", table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
