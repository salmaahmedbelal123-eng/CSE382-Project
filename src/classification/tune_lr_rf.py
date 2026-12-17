"""Tune logistic_regression (GridSearchCV) and random_forest (Optuna)
Author: Lujy (randomForest & LogisticRegression)
"""
import time

import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from src.classification.features import ROOT, build_pipeline, load_split
from src.classification.metrics import evaluate
from src.classification.models import SEED, get_models

optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT_DIR = ROOT / "outputs" / "classification"


def tune_logistic_regression_grid(X_train, y_train, cv):
    """Tune LogisticRegression using GridSearchCV (3-fold CV, F1)."""
    base_pipe = build_pipeline(
        LogisticRegression(max_iter=2000, random_state=SEED),
        X_train,
    )
    param_grid = {
        "model__C": [0.01, 0.1, 1.0, 10.0],
        "model__class_weight": [None, "balanced"],
        "model__solver": ["lbfgs", "liblinear"],
    }
    grid = GridSearchCV(
        estimator=base_pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    t0 = time.time()
    grid.fit(X_train, y_train)
    elapsed = round(time.time() - t0, 1)

    best_params = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
    return grid.best_estimator_, round(float(grid.best_score_), 4), best_params, elapsed


def tune_random_forest_optuna(X_train, y_train, cv, n_trials=20):
    """Tune RandomForestClassifier using Optuna (3-fold CV, F1)."""
    sampler = optuna.samplers.TPESampler(seed=SEED)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 350, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 8, 15, 25]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
        model = RandomForestClassifier(
            random_state=SEED,
            n_jobs=-1,
            **params,
        )
        pipe = build_pipeline(model, X_train)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        return float(scores.mean())

    t0 = time.time()
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    elapsed = round(time.time() - t0, 1)

    best_params = dict(study.best_params)
    best_model = RandomForestClassifier(
        random_state=SEED,
        n_jobs=-1,
        **best_params,
    )
    best_pipe = build_pipeline(best_model, X_train)
    best_pipe.fit(X_train, y_train)

    return best_pipe, round(float(study.best_value), 4), best_params, elapsed


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    baseline_models = get_models()
    rows = []

    # 1. Baseline models on validation set
    for name in ["logistic_regression", "random_forest"]:
        pipe = build_pipeline(baseline_models[name], X_train)
        t0 = time.time()
        pipe.fit(X_train, y_train)
        secs = round(time.time() - t0, 1)
        val_scores = evaluate(pipe, X_val, y_val)
        rows.append({
            "model": name,
            "version": "baseline",
            "tuner": "none",
            "cv_f1": None,
            **val_scores,
            "seconds": secs,
            "best_params": "default",
        })

    # 2. Tuned Logistic Regression (GridSearchCV)
    lr_pipe, lr_cv_f1, lr_params, lr_secs = tune_logistic_regression_grid(X_train, y_train, cv)
    lr_val_scores = evaluate(lr_pipe, X_val, y_val)
    rows.append({
        "model": "logistic_regression",
        "version": "tuned",
        "tuner": "grid_search",
        "cv_f1": lr_cv_f1,
        **lr_val_scores,
        "seconds": lr_secs,
        "best_params": str(lr_params),
    })

    # 3. Tuned Random Forest (Optuna)
    rf_pipe, rf_cv_f1, rf_params, rf_secs = tune_random_forest_optuna(X_train, y_train, cv, n_trials=20)
    rf_val_scores = evaluate(rf_pipe, X_val, y_val)
    rows.append({
        "model": "random_forest",
        "version": "tuned",
        "tuner": "optuna",
        "cv_f1": rf_cv_f1,
        **rf_val_scores,
        "seconds": rf_secs,
        "best_params": str(rf_params),
    })

    results_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "lr_rf_tuning_results.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved results to: {out_csv}\n")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
