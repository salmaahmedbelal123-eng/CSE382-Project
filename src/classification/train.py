"""Train the four classification models with default settings (baselines).

Run from the project root:
    python -m src.classification.train

Each model is scored on the training set (to see overfitting) and on the validation set.
Output: outputs/classification/baseline_results.csv
"""
import time

import pandas as pd

from src.classification.features import ROOT, build_pipeline, load_split
from src.classification.metrics import evaluate
from src.classification.models import get_models

OUT_DIR = ROOT / "outputs" / "classification"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    print("Train:", X_train.shape, "| Val:", X_val.shape)
    print("Accuracy of always guessing 'not canceled':", round(1 - y_val.mean(), 3))

    rows = []
    for name, model in get_models().items():
        pipe = build_pipeline(model, X_train)
        start = time.time()
        pipe.fit(X_train, y_train)                 # learns from the training rows only
        seconds = round(time.time() - start, 1)

        train_scores = evaluate(pipe, X_train, y_train)
        val_scores = evaluate(pipe, X_val, y_val)
        row = {"model": name, "version": "baseline", **val_scores,
               "train_accuracy": train_scores["accuracy"], "train_f1": train_scores["f1"],
               "train_seconds": seconds}
        if name == "decision_tree":
            # with no depth limit the tree grows until it memorizes the training data
            row["tree_depth"] = pipe.named_steps["model"].get_depth()
        rows.append(row)
        print(f"{name:24s} train F1 {train_scores['f1']:.3f}  val F1 {val_scores['f1']:.3f}")

    pd.DataFrame(rows).to_csv(OUT_DIR / "baseline_results.csv", index=False)


if __name__ == "__main__":
    main()
