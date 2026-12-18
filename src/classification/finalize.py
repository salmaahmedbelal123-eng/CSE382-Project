"""Choose the deployed classification model, test it once and save it.

Run from the project root, after train.py and tune.py:
    python -m src.classification.finalize

Selection rule (decided before opening the test set): the tuned model with the highest
VALIDATION F1 (if equal, the higher validation ROC-AUC).
We use F1 because only about 30% of bookings are canceled, so accuracy alone is misleading
(always guessing "not canceled" already gives about 70%).

The four tuned models are all scored on the test set for the report, but the test scores
are not used to choose.
"""
import ast
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier

from src.classification.features import ROOT, TARGET, build_pipeline, load_split
from src.classification.metrics import evaluate
from src.classification.models import SEED

OUT_DIR = ROOT / "outputs" / "classification"
ARTIFACT = ROOT / "artifacts" / "classification_model.joblib"
MODEL_ORDER = ["logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def build_model(name, params):
    """Rebuild a tuned model from its best settings (same fixed settings as in tune.py)."""
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=SEED, **params)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    return HistGradientBoostingClassifier(random_state=SEED, **params)


def plot_baseline_vs_tuned(results, selected):
    x = np.arange(len(MODEL_ORDER))
    baseline = results[results["version"] == "baseline"].set_index("model")
    tuned = results[results["version"] == "tuned"].set_index("model")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, [baseline.loc[m, "f1"] for m in MODEL_ORDER], 0.4, color="lightskyblue", label="baseline")
    ax.bar(x + 0.2, [tuned.loc[m, "f1"] for m in MODEL_ORDER], 0.4, color="steelblue", label="tuned")
    labels = [m.replace("_", " ") + (" *" if m == selected else "") for m in MODEL_ORDER]
    ax.set_xticks(x, labels)
    ax.set_ylabel("F1 (validation)")
    ax.set_ylim(0, 1)
    ax.set_title("Baseline vs tuned, validation set   (* = deployed model)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "baseline_vs_tuned_f1.png", dpi=150)
    plt.close(fig)


def plot_test_confusion_matrix(test, model_name):
    matrix = np.array([[test["tn"], test["fp"]], [test["fn"], test["tp"]]])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=["Not canceled (0)", "Canceled (1)"]).plot(
        cmap="Blues", values_format=",", ax=ax)
    ax.set_title(f"{model_name} (tuned), test set")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "test_confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    baseline = pd.read_csv(OUT_DIR / "baseline_results.csv")
    tuned = pd.read_csv(OUT_DIR / "tuning_results.csv")
    results = pd.concat([baseline, tuned], ignore_index=True)

    # 1. choose on the validation set
    best = tuned.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]
    selected = best["model"]
    print(f"Selected by validation F1: {selected} (val F1 {best['f1']})")

    # 2. refit every tuned model on train and score it once on the test set
    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")
    rows = []
    for _, r in results.iterrows():
        row = {"model": r["model"], "version": r["version"], "tuner": r.get("tuner", "none"),
               "cv_f1": r.get("cv_f1"), **{f"val_{m}": r[m] for m in METRICS},
               "best_params": r.get("best_params", "default")}
        if r["version"] == "tuned":
            params = ast.literal_eval(r["best_params"])   # the settings were saved as text
            pipe = build_pipeline(build_model(r["model"], params), X_train).fit(X_train, y_train)
            test = evaluate(pipe, X_test, y_test)
            row.update({f"test_{m}": test[m] for m in METRICS + ["tn", "fp", "fn", "tp"]})
            if r["model"] == selected:
                final_pipe, final_test, final_params = pipe, test, params
        rows.append(row)

    table = pd.DataFrame(rows).fillna({"tuner": "none", "best_params": "default"})
    table["order"] = table["model"].map(MODEL_ORDER.index)
    table = table.sort_values(["order", "version"]).drop(columns="order")
    table.to_csv(OUT_DIR / "final_comparison.csv", index=False)

    # 3. save the chosen pipeline (used by the app) and a short description of it
    ARTIFACT.parent.mkdir(exist_ok=True)
    joblib.dump(final_pipe, ARTIFACT)
    info = {
        "task": "classification",
        "target": TARGET,
        "prediction_point": "booking time",
        "selected_model": selected,
        "selection_rule": "tuned model with the highest validation F1 (ties: validation ROC-AUC)",
        "best_params": final_params,
        "decision_threshold": 0.5,
        "validation": {m: float(best[m]) for m in METRICS},
        "test": final_test,
        "input_columns": list(X_train.columns),
        "artifact": "artifacts/classification_model.joblib",
    }
    with open(OUT_DIR / "final_model.json", "w") as f:
        json.dump(info, f, indent=2)

    plot_baseline_vs_tuned(results, selected)
    plot_test_confusion_matrix(final_test, selected)
    print(table[["model", "version", "val_f1", "val_roc_auc", "test_f1", "test_roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
