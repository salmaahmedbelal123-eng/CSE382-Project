"""Pick the deployed classification model, evaluate it ONCE on the test set, and save it.

Run from the project root, AFTER both tuning scripts:
    python -m src.classification.tune_lr_rf
    python -m src.classification.tune_dt_hgb
    python -m src.classification.finalize

Model-selection rule (decided before looking at the test set):
    the TUNED model with the highest VALIDATION F1 is deployed (ties: higher validation ROC-AUC).
F1 is the main metric because about 30% of bookings are canceled, so accuracy alone is misleading
(always guessing "not canceled" already gives 69.8%), and both missed cancellations and false
alarms matter to the hotel.

The test set is opened only here, after the choice is made, and only once. All four tuned models
are scored on it for the report, but the test scores are NOT used to choose.

Outputs:
    outputs/classification/final_comparison.csv          baseline vs tuned, validation (+ test for tuned)
    outputs/classification/final_model.json              selected model, rule, params, val + test metrics
    outputs/classification/figures/final_baseline_vs_tuned_f1.png
    outputs/classification/figures/final_test_confusion_matrix.png
    artifacts/classification_model.joblib                fitted preprocessing + model (used by the app)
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
FIG_DIR = OUT_DIR / "figures"
ARTIFACT = ROOT / "artifacts" / "classification_model.joblib"
TUNING_FILES = ["lr_rf_tuning_results.csv", "dt_hgb_tuning_results.csv"]
MODEL_ORDER = ["logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting"]

# How each tuned model is rebuilt from its best settings (same fixed settings as in the tuning scripts).
BUILDERS = {
    "logistic_regression": lambda p: LogisticRegression(max_iter=2000, random_state=SEED, **p),
    "decision_tree": lambda p: DecisionTreeClassifier(random_state=SEED, **p),
    "random_forest": lambda p: RandomForestClassifier(random_state=SEED, n_jobs=-1, **p),
    "hist_gradient_boosting": lambda p: HistGradientBoostingClassifier(random_state=SEED, **p),
}
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def load_tuning_results():
    """Baseline and tuned validation results of all four models, from the two tuning scripts."""
    frames = [pd.read_csv(OUT_DIR / f) for f in TUNING_FILES]
    results = pd.concat(frames, ignore_index=True)
    missing = set(MODEL_ORDER) - set(results.loc[results["version"] == "tuned", "model"])
    if missing:
        raise SystemExit(f"No tuned results for {sorted(missing)}: run both tuning scripts first.")
    return results


def select_model(results):
    """Apply the stated rule on VALIDATION scores only."""
    tuned = results[results["version"] == "tuned"].sort_values(["f1", "roc_auc"], ascending=False)
    return tuned.iloc[0]


def plot_baseline_vs_tuned(results, selected):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(MODEL_ORDER))
    for i, (version, color) in enumerate([("baseline", "#9dc8f7"), ("tuned", "#257de0")]):
        rows = results[results["version"] == version].set_index("model")
        ax.bar(x + (i - 0.5) * 0.38, [rows.loc[m, "f1"] for m in MODEL_ORDER], 0.35,
               color=color, label=version)
    ax.set_xticks(x, [m.replace("_", " ") + (" *" if m == selected else "") for m in MODEL_ORDER])
    ax.set_ylabel("F1 (validation)")
    ax.set_ylim(0, 1)
    ax.set_title("Baseline vs tuned, validation set   (* = deployed model)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_baseline_vs_tuned_f1.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT.parent.mkdir(exist_ok=True)
    results = load_tuning_results()
    best = select_model(results)
    print(f"Selected by validation F1: {best['model']} (val F1 {best['f1']}, val ROC-AUC {best['roc_auc']})")

    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")          # opened once, after the choice

    rows, final_pipe = [], None
    for _, r in results.sort_values(["model", "version"]).iterrows():
        row = {"model": r["model"], "version": r["version"], "tuner": r["tuner"],
               "cv_f1": r["cv_f1"], **{f"val_{m}": r[m] for m in METRICS},
               "best_params": r["best_params"]}
        if r["version"] == "tuned":
            params = ast.literal_eval(r["best_params"])
            pipe = build_pipeline(BUILDERS[r["model"]](params), X_train).fit(X_train, y_train)
            test = evaluate(pipe, X_test, y_test)
            row.update({f"test_{m}": test[m] for m in METRICS + ["tn", "fp", "fn", "tp"]})
            if r["model"] == best["model"]:
                final_pipe, final_test, final_params = pipe, test, params
        rows.append(row)

    table = pd.DataFrame(rows)
    table["model"] = pd.Categorical(table["model"], MODEL_ORDER, ordered=True)
    table = table.sort_values(["model", "version"])
    table.to_csv(OUT_DIR / "final_comparison.csv", index=False)

    joblib.dump(final_pipe, ARTIFACT)
    info = {
        "task": "classification",
        "target": TARGET,
        "prediction_point": "booking time",
        "selected_model": best["model"],
        "selection_rule": "tuned model with the highest validation F1 (ties: validation ROC-AUC)",
        "best_params": {k: v for k, v in final_params.items()},
        "decision_threshold": 0.5,
        "validation": {m: float(best[m]) for m in METRICS},
        "test": {m: final_test[m] for m in METRICS + ["tn", "fp", "fn", "tp"]},
        "input_columns": list(X_train.columns),
        "artifact": str(ARTIFACT.relative_to(ROOT)),
    }
    with open(OUT_DIR / "final_model.json", "w") as f:
        json.dump(info, f, indent=2)

    plot_baseline_vs_tuned(results, best["model"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ConfusionMatrixDisplay.from_estimator(final_pipe, X_test, y_test,
                                          display_labels=["Not canceled (0)", "Canceled (1)"],
                                          cmap="Blues", values_format=",", ax=ax)
    ax.set_title(f"{best['model']} (tuned), TEST set")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_test_confusion_matrix.png", dpi=150)
    plt.close(fig)

    cols = ["model", "version", "val_f1", "val_recall", "val_roc_auc", "test_f1", "test_roc_auc"]
    print(table[cols].to_string(index=False))
    print(f"\nDeployed: {best['model']} -> {ARTIFACT}")
    print("Test:", info["test"])


if __name__ == "__main__":
    main()
