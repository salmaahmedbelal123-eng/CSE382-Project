"""Hyperparameter tuning of the four classification models.

Run from the project root (after train.py):
    python -m src.classification.tune

    Logistic Regression     GridSearchCV         (tries every combination)
    Decision Tree           RandomizedSearchCV   (40 random combinations)
    Random Forest           Optuna               (20 trials)
    HistGradientBoosting    Optuna               (25 trials)

All of them use 3-fold stratified CV on the training set and maximize F1.
The best setting is then scored once on the validation set. The test set is not used.
Output: outputs/classification/tuning_results.csv
"""
import time

import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from src.classification.features import ROOT, build_pipeline, load_split
from src.classification.metrics import evaluate
from src.classification.models import SEED

optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT_DIR = ROOT / "outputs" / "classification"

LR_GRID = {
    "model__C": [0.01, 0.1, 1.0, 10.0],
    "model__class_weight": [None, "balanced"],
    "model__solver": ["lbfgs", "liblinear"],
}
DT_SPACE = {
    "model__max_depth": [5, 8, 10, 13, 15, 20, 25, None],
    "model__min_samples_split": [2, 5, 10, 20, 50],
    "model__min_samples_leaf": [1, 2, 5, 10, 20, 50],
    "model__criterion": ["gini", "entropy"],
    "model__class_weight": [None, "balanced"],
}


def remove_prefix(params):
    # "model__C" -> "C"
    return {name.replace("model__", ""): value for name, value in params.items()}


def tune_logistic_regression(X_train, y_train, cv):
    pipe = build_pipeline(LogisticRegression(max_iter=2000, random_state=SEED), X_train)
    search = GridSearchCV(pipe, LR_GRID, scoring="f1", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_score_, remove_prefix(search.best_params_)


def tune_decision_tree(X_train, y_train, cv):
    pipe = build_pipeline(DecisionTreeClassifier(random_state=SEED), X_train)
    search = RandomizedSearchCV(pipe, DT_SPACE, n_iter=40, scoring="f1", cv=cv,
                                random_state=SEED, n_jobs=-1)
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_score_, remove_prefix(search.best_params_)


def tune_random_forest(X_train, y_train, cv):
    # Optuna calls this function once per trial with new values and keeps the best CV F1
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 350, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 8, 15, 25]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
        pipe = build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=-1, **params), X_train)
        return cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1).mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=20)

    best = study.best_params
    pipe = build_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=-1, **best), X_train)
    pipe.fit(X_train, y_train)
    return pipe, study.best_value, best


def tune_hist_gradient_boosting(X_train, y_train, cv):
    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 100, 500, step=50),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
        pipe = build_pipeline(HistGradientBoostingClassifier(random_state=SEED, **params), X_train)
        return cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1).mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=25)

    best = study.best_params
    pipe = build_pipeline(HistGradientBoostingClassifier(random_state=SEED, **best), X_train)
    pipe.fit(X_train, y_train)
    return pipe, study.best_value, best


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    tuners = [
        ("logistic_regression", "grid_search", tune_logistic_regression),
        ("decision_tree", "random_search", tune_decision_tree),
        ("random_forest", "optuna", tune_random_forest),
        ("hist_gradient_boosting", "optuna", tune_hist_gradient_boosting),
    ]
    rows = []
    for name, tuner, tune in tuners:
        start = time.time()
        pipe, cv_f1, best_params = tune(X_train, y_train, cv)
        seconds = round(time.time() - start, 1)
        rows.append({"model": name, "version": "tuned", "tuner": tuner, "cv_f1": round(cv_f1, 4),
                     **evaluate(pipe, X_val, y_val), "seconds": seconds, "best_params": str(best_params)})
        print(f"{name}: CV F1 {cv_f1:.4f} | best {best_params} | {seconds}s")

    pd.DataFrame(rows).to_csv(OUT_DIR / "tuning_results.csv", index=False)


if __name__ == "__main__":
    main()
