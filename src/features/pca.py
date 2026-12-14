"""PCA helpers for the CSE382 hotel project.

Rule: PCA is only ever FITTED on training data. These helpers are for
analysing the variance and choosing the number of components (k).
The PCA used inside models is created with make_pca() and placed in a Pipeline.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

SEED = 42  # fixed random seed so results are reproducible


def explained_variance_table(X_train, seed=SEED):
    """Fit PCA keeping ALL components and return a table of how much variance each one explains."""
    pca = PCA(n_components=None, random_state=seed)
    pca.fit(X_train)
    ratio = pca.explained_variance_ratio_
    return pd.DataFrame({
        "component": np.arange(1, len(ratio) + 1),
        "eigenvalue": pca.explained_variance_,
        "explained_variance_ratio": ratio,
        "cumulative_variance": np.cumsum(ratio),
    })


def choose_n_components(table, threshold=0.95):
    """Smallest number of components whose cumulative variance reaches the threshold."""
    reached = table["cumulative_variance"] >= threshold
    return int(reached.idxmax() + 1)


def kaiser_count(table):
    """Number of components with eigenvalue > 1 (only meaningful on standardized data)."""
    return int((table["eigenvalue"] > 1).sum())


def plot_scree(table, k, threshold, path):
    """Save a scree plot (left) and a cumulative-variance plot (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(table["component"], table["explained_variance_ratio"], marker="o", markersize=3)
    axes[0].set(title="Scree plot", xlabel="Principal component", ylabel="Explained variance ratio")

    axes[1].plot(table["component"], table["cumulative_variance"], marker="o", markersize=3)
    axes[1].axhline(threshold, linestyle="--", color="red", label=f"{threshold:.0%} threshold")
    axes[1].axvline(k, linestyle="--", color="green", label=f"k = {k}")
    axes[1].set(title="Cumulative explained variance", xlabel="Number of components",
                ylabel="Cumulative variance")
    axes[1].legend()

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_loadings(pca, feature_names, n_components=3, top_k=8):
    """For the first components, list the features with the largest weights (|loading|)."""
    rows = []
    for i in range(min(n_components, pca.components_.shape[0])):
        weights = pd.Series(pca.components_[i], index=feature_names)
        biggest = weights.abs().sort_values(ascending=False).head(top_k).index
        for name in biggest:
            rows.append({"component": f"PC{i + 1}", "feature": name, "loading": weights[name]})
    return pd.DataFrame(rows)


def make_pca(n_components, seed=SEED):
    """The PCA step teammates put inside their Pipeline (unfitted)."""
    return PCA(n_components=n_components, random_state=seed)
