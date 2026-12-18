
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

N_CLASSES = 2  


def make_lda():
  
    return LinearDiscriminantAnalysis(n_components=N_CLASSES - 1, solver="svd")


def top_lda_weights(fitted_lda, feature_names, top_k=10):
   
    import pandas as pd
    weights = pd.Series(fitted_lda.scalings_[:, 0], index=feature_names)
    order = weights.abs().sort_values(ascending=False).index[:top_k]
    return weights[order].rename("lda_weight").reset_index().rename(columns={"index": "feature"})
