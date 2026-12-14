"""Train UNTUNED (default settings) classification models and score them on the
TRAINING set (to see overfitting) and the VALIDATION set. The test set is not used.

Run from the project root folder:
    python -m src.classification.train

Outputs:
    outputs/classification/baseline_results.csv
    outputs/classification/figures/<model>_baseline_confusion_matrix.png
    outputs/classification/figures/<model>_baseline_precision_recall.png

Author: Lujy (classification part)
"""
import time

import matplotlib
matplotlib.use("Agg")                    # save figures to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from src.classification.features import ROOT, build_pipeline, load_split
from src.classification.metrics import evaluate
from src.classification.models import get_models

OUT_DIR = ROOT / "outputs" / "classification"
FIG_DIR = OUT_DIR / "figures"


def save_confusion_matrix(pipe, X, y, name):
    """Confusion matrix on the validation set: true class (rows) vs predicted class (columns)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ConfusionMatrixDisplay.from_estimator(
        pipe, X, y,
        display_labels=["Not canceled (0)", "Canceled (1)"],
        cmap="Blues", values_format=",", ax=ax,
    )
    ax.set_title(f"{name} (untuned), validation set")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}_baseline_confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_precision_recall(pipe, X, y, scores, name):
    """Precision-recall curve on the validation set, with the no-skill line and the 0.5 threshold point."""
    fig, ax = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_estimator(pipe, X, y, name=f"{name} (untuned)", ax=ax)
    ax.axhline(y.mean(), color="gray", linestyle="--", label=f"No-skill baseline ({y.mean():.2f})")
    ax.scatter(scores["recall"], scores["precision"], color="red", zorder=5, label="Threshold 0.5")
    ax.set_title("Precision-recall curve (validation set)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}_baseline_precision_recall.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    print("Train:", X_train.shape, "| Val:", X_val.shape)
    print("Columns used:", list(X_train.columns))
    print("Cancellation rate in train:", round(y_train.mean(), 3))
    print("Accuracy of always guessing 'not canceled':", round(1 - y_val.mean(), 3))

    rows = []
    for name, model in get_models().items():
        pipe = build_pipeline(model, X_train)
        start = time.time()
        pipe.fit(X_train, y_train)                         # learns ONLY from the training rows
        seconds = round(time.time() - start, 1)

        train_scores = evaluate(pipe, X_train, y_train)    # rows it has already seen
        val_scores = evaluate(pipe, X_val, y_val)          # rows it has never seen

        row = {"model": name, "version": "baseline", **val_scores,
               "train_accuracy": train_scores["accuracy"], "train_f1": train_scores["f1"],
               "train_seconds": seconds}
        fitted = pipe.named_steps["model"]
        if hasattr(fitted, "get_depth"):                   # decision tree: how big did it grow?
            row["tree_depth"] = fitted.get_depth()
            row["tree_leaves"] = fitted.get_n_leaves()
        rows.append(row)

        save_confusion_matrix(pipe, X_val, y_val, name)
        save_precision_recall(pipe, X_val, y_val, val_scores, name)

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "baseline_results.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
