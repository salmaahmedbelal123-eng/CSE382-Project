"""LDA helpers for the CSE382 hotel project (classification task only).

Rule: LDA is only ever FITTED on training data, inside a sklearn Pipeline
(preprocessing -> LDA -> model), exactly like PCA in src/features/pca.py.

LDA is supervised: it uses the class labels to find the direction that best separates
"canceled" from "not canceled". It can keep at most (number of classes - 1) components,
so for IsCanceled (2 classes) it always produces exactly ONE feature, the LDA score.
"""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

N_CLASSES = 2   # IsCanceled: 0 / 1


def make_lda():
    """The (unfitted) LDA step teammates put inside their Pipeline: 2 classes -> 1 component."""
    return LinearDiscriminantAnalysis(n_components=N_CLASSES - 1, solver="svd")


def top_lda_weights(fitted_lda, feature_names, top_k=10):
    """Features with the largest absolute weight on the LDA direction (which columns drive the score)."""
    import pandas as pd
    weights = pd.Series(fitted_lda.scalings_[:, 0], index=feature_names)
    order = weights.abs().sort_values(ascending=False).index[:top_k]
    return weights[order].rename("lda_weight").reset_index().rename(columns={"index": "feature"})
