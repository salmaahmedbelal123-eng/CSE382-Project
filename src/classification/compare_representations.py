"""Original features vs PCA vs LDA for the classification task.

Run from the project root:
    python -m src.classification.compare_representations

Same data, same 3-fold CV, same default models. Only the features change:
    original : preprocessing -> model
    pca      : preprocessing -> PCA (smallest k with 95% of the variance) -> model
    lda      : preprocessing -> LDA (1 component, the maximum for 2 classes) -> model
PCA and LDA are inside the pipeline, so they are only fitted on training data.
The test set is not used.
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.classification.features import ROOT, build_preprocessor, load_split
from src.classification.metrics import evaluate
from src.features.pca import choose_k, cumulative_variance

SEED = 42
OUT_DIR = ROOT / "outputs" / "classification"
MODEL_NAMES = ["logistic_regression", "hist_gradient_boosting"]
REPRESENTATIONS = ["original", "pca", "lda"]


def new_model(name):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=SEED)
    return HistGradientBoostingClassifier(random_state=SEED)


def make_pipeline(model, X_train, representation, k):
    steps = [("prep", build_preprocessor(X_train))]
    if representation == "pca":
        steps.append(("reduce", PCA(n_components=k, random_state=SEED)))
    elif representation == "lda":
        steps.append(("reduce", LinearDiscriminantAnalysis(n_components=1)))
    steps.append(("model", model))
    return Pipeline(steps)


def plot_comparison(results):
    x = np.arange(len(MODEL_NAMES))
    colors = {"original": "steelblue", "pca": "darkorange", "lda": "seagreen"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, rep in enumerate(REPRESENTATIONS):
        rows = results[results["representation"] == rep].set_index("model")
        ax.bar(x + (i - 1) * 0.27, [rows.loc[m, "val_f1"] for m in MODEL_NAMES], 0.25,
               color=colors[rep], label=rep)
    ax.set_xticks(x, [m.replace("_", " ") for m in MODEL_NAMES])
    ax.set_ylabel("F1 (validation)")
    ax.set_ylim(0, 1)
    ax.set_title("Original vs PCA vs LDA features (same models, same data)")
    ax.legend(title="Features")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "representation_comparison.png", dpi=150)
    plt.close(fig)


def plot_lda_scores(lda_pipe, X_val, y_val):
    """How well the single LDA feature separates the two classes (validation set)."""
    scores = lda_pipe.transform(X_val)[:, 0]
    bins = np.linspace(scores.min(), scores.max(), 50)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores[y_val.values == 0], bins=bins, alpha=0.6, color="steelblue", label="Not canceled (0)")
    ax.hist(scores[y_val.values == 1], bins=bins, alpha=0.6, color="darkorange", label="Canceled (1)")
    ax.set_xlabel("LDA score")
    ax.set_ylabel("Bookings")
    ax.set_title("LDA score by class, validation set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "lda_scores.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    # PCA: choose k on the training set only
    Z = build_preprocessor(X_train).fit_transform(X_train)
    k = choose_k(cumulative_variance(Z), 0.95)
    n_features = {"original": Z.shape[1], "pca": k, "lda": 1}
    print(f"Encoded features: {Z.shape[1]} | PCA keeps {k} | LDA keeps 1")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    rows = []
    for model_name in MODEL_NAMES:
        for rep in REPRESENTATIONS:
            pipe = make_pipeline(new_model(model_name), X_train, rep, k)
            start = time.time()
            cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["f1", "roc_auc", "accuracy"])
            pipe.fit(X_train, y_train)
            seconds = round(time.time() - start, 1)
            val = evaluate(pipe, X_val, y_val)
            rows.append({"model": model_name, "representation": rep, "n_features": n_features[rep],
                         "cv_f1": round(cv_res["test_f1"].mean(), 4),
                         "cv_roc_auc": round(cv_res["test_roc_auc"].mean(), 4),
                         "cv_accuracy": round(cv_res["test_accuracy"].mean(), 4),
                         "val_f1": val["f1"], "val_roc_auc": val["roc_auc"], "val_accuracy": val["accuracy"],
                         "seconds": seconds})
            print(f"{model_name:24s} {rep:9s} val F1 {val['f1']:.3f}  val ROC-AUC {val['roc_auc']:.3f}")

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "representation_comparison.csv", index=False)
    plot_comparison(results)

    # save the fitted preprocessing + LDA so it can be reused
    lda_pipe = Pipeline([("prep", build_preprocessor(X_train)), ("lda", LinearDiscriminantAnalysis(n_components=1))])
    lda_pipe.fit(X_train, y_train)
    (ROOT / "artifacts").mkdir(exist_ok=True)
    joblib.dump(lda_pipe, ROOT / "artifacts" / "lda_classification_pipeline.joblib")
    plot_lda_scores(lda_pipe, X_val, y_val)


if __name__ == "__main__":
    main()
