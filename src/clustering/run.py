
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.clustering.evaluation import VALIDITY_RULE, evaluate, pick_best
from src.clustering.features import (DROP_REASONS, INPUT_FEATURES, RANDOM_STATE, ROOT, SAMPLE_SIZE,
                                     VARIANCE_TARGET, bool_cols, build_preprocessor, cat_cols,
                                     load_bookings, num_cols)
from src.features.pca import choose_k, cumulative_variance

OUT_DIR = ROOT / "outputs" / "clustering"
MODEL_PATH = ROOT / "artifacts" / "clustering_model.joblib"
ALGORITHMS = ["KMeans", "Agglomerative", "DBSCAN"]

BASELINES = {
    "KMeans": {"n_clusters": 8, "init": "k-means++", "n_init": 10},
    "Agglomerative": {"n_clusters": 5, "linkage": "ward"},
    "DBSCAN": {"eps": 0.5, "min_samples": 5},
}

K_VALUES = list(range(2, 11))
KMEANS_INITS = ["k-means++", "random"]
KMEANS_N_INITS = [10, 20]
LINKAGES = ["ward", "complete", "average"]
DBSCAN_EPS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]
DBSCAN_MIN_SAMPLES = [5, 10, 20, 50]


def params_text(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def fit_predict(algorithm, params, X_pca, sample_idx):
    if algorithm == "KMeans":
        model = KMeans(**params, random_state=RANDOM_STATE).fit(X_pca)   # all bookings
        return model.labels_[sample_idx], model
    X_sample = X_pca[sample_idx]
    if algorithm == "Agglomerative":
        return AgglomerativeClustering(**params, metric="euclidean").fit_predict(X_sample), None
    return DBSCAN(**params).fit_predict(X_sample), None

def all_settings():
    settings = []
    for k in K_VALUES:
        for init in KMEANS_INITS:
            for n_init in KMEANS_N_INITS:
                settings.append(("KMeans", {"n_clusters": k, "init": init, "n_init": n_init}))
    for k in K_VALUES:
        for link in LINKAGES:
            settings.append(("Agglomerative", {"n_clusters": k, "linkage": link}))
    for eps in DBSCAN_EPS:
        for min_samples in DBSCAN_MIN_SAMPLES:
            settings.append(("DBSCAN", {"eps": eps, "min_samples": min_samples}))
    return settings

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_bookings()
    preprocessor, pca, X_pca = fit_preprocessing_and_pca(df)
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_pca), SAMPLE_SIZE, replace=False)
    X_sample = X_pca[sample_idx]
    print(f"Bookings: {len(df):,} | PCA components: {pca.n_components_} "
          f"({pca.explained_variance_ratio_.sum():.1%} of the variance)")

    baseline_rows = {}
    for name in ALGORITHMS:
        start = time.time()
        labels, _ = fit_predict(name, BASELINES[name], X_pca, sample_idx)
        baseline_rows[name] = {"seconds": time.time() - start, **evaluate(X_sample, labels)}
    print("Tuning (Agglomerative is the slowest part)...")
    rows = []
    for name, params in all_settings():
        start = time.time()
        labels, _ = fit_predict(name, params, X_pca, sample_idx)
        rows.append({"algorithm": name, "params": params_text(params), "time_s": round(time.time() - start, 2),
                     **evaluate(X_sample, labels), "settings": params})
    tuning = pd.DataFrame(rows)
    tuning.drop(columns="settings").to_csv(OUT_DIR / "tuning_results.csv", index=False)

    best = {name: pick_best(tuning[tuning["algorithm"] == name])["settings"] for name in ALGORITHMS}
    for name in ALGORITHMS:
        print(f"  best {name}: {params_text(best[name])}")
