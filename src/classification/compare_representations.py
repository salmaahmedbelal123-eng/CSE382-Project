"""Original features vs PCA vs LDA for the classification task (IsCanceled).

Run from the project root:
    python -m src.classification.compare_representations

Controlled experiment: same data (train/val), same leakage-free columns, same preprocessing,
same 3-fold CV on train, same metrics, same default model settings. ONLY the feature
representation changes:
    original : preprocessing -> model
    pca      : preprocessing -> PCA (k = smallest k reaching 95% variance on TRAIN) -> model
    lda      : preprocessing -> LDA (1 component, the max for 2 classes) -> model
PCA and LDA are fitted inside the pipeline, on training folds only. The test set is not used.

Outputs:
    outputs/classification/representation_comparison.csv
    outputs/classification/lda_top_weights.csv
    outputs/classification/figures/representation_comparison.png
    outputs/classification/figures/lda_scores_validation.png
    artifacts/lda_classification_pipeline.joblib   (preprocessing + fitted LDA, reusable)
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")                    # save figures to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.classification.features import ROOT, build_preprocessor, load_split
from src.classification.metrics import evaluate
from src.features.lda import make_lda, top_lda_weights
from src.features.pca import choose_n_components, explained_variance_table, make_pca

SEED = 42
PCA_THRESHOLD = 0.95
OUT_DIR = ROOT / "outputs" / "classification"
FIG_DIR = OUT_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"

# Default settings for every model: only the representation changes between runs.
MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
}
REPRESENTATIONS = ["original", "pca", "lda"]
COLORS = {"original": "#257de0", "pca": "#f47230", "lda": "#00b894"}   # fixed order, colorblind-safe


def choose_pca_k(X_train):
    """Fit the preprocessing on TRAIN only and pick the smallest k reaching 95% variance."""
    Z = build_preprocessor(X_train).fit_transform(X_train)
    table = explained_variance_table(Z)
    return choose_n_components(table, PCA_THRESHOLD), Z.shape[1]


def make_pipeline(model, X_train, representation, k):
    """preprocessing -> (optional PCA or LDA) -> model, all inside ONE Pipeline."""
    steps = [("prep", build_preprocessor(X_train))]
    if representation == "pca":
        steps.append(("reduce", make_pca(k)))
    elif representation == "lda":
        steps.append(("reduce", make_lda()))
    steps.append(("model", model))
    return Pipeline(steps)


def plot_comparison(results):
    """Validation F1 and ROC-AUC per model, one bar per representation."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    models = list(MODELS)
    x = np.arange(len(models))
    width = 0.26
    for ax, metric, title in [(axes[0], "val_f1", "F1 (validation)"),
                              (axes[1], "val_roc_auc", "ROC-AUC (validation)")]:
        for i, rep in enumerate(REPRESENTATIONS):
            rep_rows = results[results["representation"] == rep].set_index("model")
            vals = [rep_rows.loc[m, metric] for m in models]
            ax.bar(x + (i - 1) * width, vals, width - 0.03, color=COLORS[rep], label=rep)
        ax.set_xticks(x, [m.replace("_", " ") for m in models])
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(title="Features", frameon=False)
    fig.suptitle("Original vs PCA vs LDA features (same models, same data)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "representation_comparison.png", dpi=150)
    plt.close(fig)


def plot_lda_scores(lda_pipe, X_val, y_val):
    """How well the single LDA feature separates the two classes on the validation set."""
    scores = lda_pipe.transform(X_val)[:, 0]
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(scores.min(), scores.max(), 50)
    ax.hist(scores[y_val.values == 0], bins=bins, alpha=0.6, color="#257de0", label="Not canceled (0)")
    ax.hist(scores[y_val.values == 1], bins=bins, alpha=0.6, color="#f47230", label="Canceled (1)")
    ax.set_xlabel("LDA score (the one LDA component)")
    ax.set_ylabel("Bookings")
    ax.set_title("LDA score by class, validation set")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lda_scores_validation.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    k, n_encoded = choose_pca_k(X_train)
    print(f"Encoded features: {n_encoded} | PCA keeps k={k} ({PCA_THRESHOLD:.0%} variance) | LDA keeps 1")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    rows = []
    for model_name, make_model in MODELS.items():
        for rep in REPRESENTATIONS:
            pipe = make_pipeline(make_model(), X_train, rep, k)
            start = time.time()
            cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["f1", "roc_auc", "accuracy"])
            pipe.fit(X_train, y_train)                    # final fit on the whole training set
            seconds = round(time.time() - start, 1)
            val = evaluate(pipe, X_val, y_val)
            rows.append({
                "model": model_name, "representation": rep,
                "n_features": {"original": n_encoded, "pca": k, "lda": 1}[rep],
                "cv_f1": round(cv_res["test_f1"].mean(), 4),
                "cv_f1_std": round(cv_res["test_f1"].std(), 4),
                "cv_roc_auc": round(cv_res["test_roc_auc"].mean(), 4),
                "cv_accuracy": round(cv_res["test_accuracy"].mean(), 4),
                **{f"val_{m}": v for m, v in val.items()},
                "seconds": seconds,
            })
            print(f"{model_name:24s} {rep:9s} cv F1 {rows[-1]['cv_f1']:.3f}  val F1 {val['f1']:.3f}  "
                  f"val ROC-AUC {val['roc_auc']:.3f}  ({seconds}s)")

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "representation_comparison.csv", index=False)
    plot_comparison(results)

    # Save the fitted preprocessing + LDA (the reusable dimensionality-reduction artifact).
    lda_pipe = Pipeline([("prep", build_preprocessor(X_train)), ("lda", make_lda())])
    lda_pipe.fit(X_train, y_train)
    joblib.dump(lda_pipe, ARTIFACTS_DIR / "lda_classification_pipeline.joblib")
    names = lda_pipe.named_steps["prep"].get_feature_names_out()
    top_lda_weights(lda_pipe.named_steps["lda"], names).to_csv(OUT_DIR / "lda_top_weights.csv", index=False)
    plot_lda_scores(lda_pipe, X_val, y_val)

    print("\n", results[["model", "representation", "n_features", "cv_f1", "val_f1",
                         "val_roc_auc", "val_accuracy", "seconds"]].to_string(index=False))


if __name__ == "__main__":
    main()
