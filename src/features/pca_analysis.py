import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data.loader import PROJECT_ROOT
from src.features.pca import choose_k, cumulative_variance
from src.preprocessing.feature_matrix import (CLASSIFICATION_DROP_COLS, REGRESSION_DROP_COLS,
                                              build_preprocessor, split_columns)

OUT_DIR = PROJECT_ROOT / "outputs" / "pca"
THRESHOLD = 0.95
DROP_COLS = {"regression": REGRESSION_DROP_COLS, "classification": CLASSIFICATION_DROP_COLS}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "train.csv")

    rows = []
    fig, ax = plt.subplots(figsize=(7, 4))
    for task, drop_cols in DROP_COLS.items():
        X = train.drop(columns=drop_cols)
        numeric_cols, text_cols, agent_cols = split_columns(X)
        Z = build_preprocessor(numeric_cols, text_cols, agent_cols).fit_transform(X)

        cumulative = cumulative_variance(Z)
        k = choose_k(cumulative, THRESHOLD)
        rows.append({"task": task, "n_features_before_encoding": X.shape[1],
                     "n_features_after_encoding": Z.shape[1],
                     "k_90pct": choose_k(cumulative, 0.90), "k_95pct": k})
        ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o", markersize=3,
                label=f"{task} (k = {k})")

    ax.axhline(THRESHOLD, color="red", linestyle="--", label="95% of the variance")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA on the training set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "cumulative_variance.png", dpi=150)
    plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "pca_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
