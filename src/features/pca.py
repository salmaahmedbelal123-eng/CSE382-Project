import numpy as np
from sklearn.decomposition import PCA

SEED = 42


def cumulative_variance(X_train):
    
    pca = PCA(random_state=SEED).fit(X_train)
    return np.cumsum(pca.explained_variance_ratio_)


def choose_k(cumulative, threshold):
    
    return int(np.argmax(cumulative >= threshold) + 1)
