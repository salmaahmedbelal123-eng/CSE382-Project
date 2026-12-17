"""Tune decision_tree (RandomizedSearchCV) and hist_gradient_boosting (Optuna) on classification.

Run from the project root:
    python -m src.classification.tune_dt_hgb

Same protocol as tune_lr_rf.py: 3-fold stratified CV on the TRAINING set, scored by F1,
then one score on the validation set. The test set is not used.

Output: outputs/classification/dt_hgb_tuning_results.csv (same columns as lr_rf_tuning_results.csv)
"""
import time

import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from src.classification.features import ROOT, build_pipeline, load_split
from src.classification.metrics import evaluate
from src.classification.models import SEED, get_models

optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT_DIR = ROOT / "outputs" / "classification"

DT_SEARCH_SPACE = {
    "model__max_depth": [5, 8, 10, 13, 15, 20, 25, None],
    "model__min_samples_split": [2, 5, 10, 20, 50],
    "model__min_samples_leaf": [1, 2, 5, 10, 20, 50],
    "model__criterion": ["gini", "entropy"],
    "model__class_weight": [None, "balanced"],
}
HGB_TRIALS = 25


def tune_decision_tree_random(X_train, y_train, cv, n_iter=40):
    """Tune DecisionTreeClassifier using RandomizedSearchCV (3-fold CV, F1)."""
    search = RandomizedSearchCV(
        estimator=build_pipeline(DecisionTreeClassifier(random_state=SEED), X_train),
        param_distributions=DT_SEARCH_SPACE,
        n_iter=n_iter,
        scoring="f1",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
        refit=True,
    )
    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = round(time.time() - t0, 1)
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, round(float(search.best_score_), 4), best_params, elapsed


def tune_hist_gradient_boosting_optuna(X_train, y_train, cv, n_trials=HGB_TRIALS):
    """Tune HistGradientBoostingClassifier using Optuna (3-fold CV, F1)."""
    sampler = optuna.samplers.TPESampler(seed=SEED)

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
        return float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1).mean())

    t0 = time.time()
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    elapsed = round(time.time() - t0, 1)

    best_params = dict(study.best_params)
    best_pipe = build_pipeline(HistGradientBoostingClassifier(random_state=SEED, **best_params), X_train)
    best_pipe.fit(X_train, y_train)
    return best_pipe, round(float(study.best_value), 4), best_params, elapsed


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    baseline_models = get_models()
    rows = []

    # 1. Baseline models on the validation set
    for name in ["decision_tree", "hist_gradient_boosting"]:
        pipe = build_pipeline(baseline_models[name], X_train)
        t0 = time.time()
        pipe.fit(X_train, y_train)
        secs = round(time.time() - t0, 1)
        rows.append({"model": name, "version": "baseline", "tuner": "none", "cv_f1": None,
                     **evaluate(pipe, X_val, y_val), "seconds": secs, "best_params": "default"})

    # 2. Tuned Decision Tree (RandomizedSearchCV) and 3. tuned HistGradientBoosting (Optuna)
    for name, tuner, tune in [("decision_tree", "random_search", tune_decision_tree_random),
                              ("hist_gradient_boosting", "optuna", tune_hist_gradient_boosting_optuna)]:
        pipe, cv_f1, params, secs = tune(X_train, y_train, cv)
        rows.append({"model": name, "version": "tuned", "tuner": tuner, "cv_f1": cv_f1,
                     **evaluate(pipe, X_val, y_val), "seconds": secs, "best_params": str(params)})
        print(f"{name}: CV F1 {cv_f1} | best {params} | {secs}s")

    results = pd.DataFrame(rows)
    out_csv = OUT_DIR / "dt_hgb_tuning_results.csv"
    results.to_csv(out_csv, index=False)
    print(f"\nSaved results to: {out_csv}\n")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
