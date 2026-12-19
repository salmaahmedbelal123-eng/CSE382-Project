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


def cluster_profile(data, labels, algorithm):
    d = data.copy()
    d["cluster"] = labels
    d = d[d["cluster"] != -1]
    most_common = lambda column: column.mode().iloc[0]
    profile = d.groupby("cluster").agg(
        bookings=("LeadTime", "size"),
        lead_time=("LeadTime", "mean"),
        adr=("ADR", "mean"),
        adults=("Adults", "mean"),
        has_children=("HasChildren", "mean"),
        total_nights=("TotalNights", "mean"),
        weekend_nights=("StaysInWeekendNights", "mean"),
        repeated_guest=("IsRepeatedGuest", "mean"),
        company=("has_company", "mean"),
        top_meal=("Meal", most_common),
        top_channel=("DistributionChannel", most_common),
        top_room=("ReservedRoomType", most_common),
        special_requests=("TotalOfSpecialRequests", "mean"),
        parking=("RequiredCarParkingSpaces", "mean"),
        top_market_segment=("MarketSegment", most_common),
        non_refund=("DepositType", lambda s: (s == "Non Refund").mean()),
        cancel_rate=("IsCanceled", "mean"),
    )
    profile.insert(1, "share_pct", 100 * profile["bookings"] / profile["bookings"].sum())
    profile.insert(0, "algorithm", algorithm)
    return profile.round(2).reset_index()


def plot_pca_2d(X_sample, final_labels, pca):
    var = pca.explained_variance_ratio_
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    for ax, name in zip(axes, ALGORITHMS):
        labels = final_labels[name]
        noise = labels == -1
        ax.scatter(X_sample[noise, 0], X_sample[noise, 1], s=3, c="lightgray", label="noise")
        ax.scatter(X_sample[~noise, 0], X_sample[~noise, 1], s=3, c=labels[~noise], cmap="tab10", alpha=0.6)
        ax.set_title(f"{name} (tuned): {len(np.unique(labels[~noise]))} clusters")
        ax.set_xlabel(f"PC1 ({var[0]:.0%} of variance)")
    axes[0].set_ylabel(f"PC2 ({var[1]:.0%} of variance)")
    fig.suptitle(f"Final clusters on the first two principal components ({SAMPLE_SIZE:,}-booking sample)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_2d_clusters.png", dpi=130)
    plt.close(fig)


def plot_dendrogram(X_sample, params):
    k = params["n_clusters"]
    tree = linkage(X_sample, method=params["linkage"], metric="euclidean")
    cut_height = (tree[-k, 2] + tree[-k + 1, 2]) / 2      
    fig = plt.figure(figsize=(10, 5))
    dendrogram(tree, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=8,
               color_threshold=cut_height)
    plt.axhline(cut_height, color="red", linestyle="--", label=f"cut -> {k} clusters")
    plt.title(f"Agglomerative dendrogram ({params['linkage']} linkage, {SAMPLE_SIZE:,}-booking sample)")
    plt.ylabel("Merge distance")
    plt.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "agglomerative_dendrogram.png", dpi=130)
    plt.close(fig)


def fit_preprocessing_and_pca(df):
    preprocessor = build_preprocessor()
    X_processed = preprocessor.fit_transform(df[INPUT_FEATURES])
    n_components = choose_k(cumulative_variance(X_processed), VARIANCE_TARGET)
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_processed)
    return preprocessor, pca, X_pca


def save_pipeline(preprocessor, pca, kmeans):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(Pipeline([("preprocess", preprocessor), ("pca", pca), ("kmeans", kmeans)]), MODEL_PATH)


def save_deployed_model():
    with open(OUT_DIR / "best_configs.json") as f:
        params = json.load(f)["best"]["KMeans"]["params"]
    preprocessor, pca, X_pca = fit_preprocessing_and_pca(load_bookings())
    kmeans = KMeans(**params, random_state=RANDOM_STATE).fit(X_pca)
    save_pipeline(preprocessor, pca, kmeans)
    return MODEL_PATH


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
#to push 
    final_labels, scores, comparison = {}, {}, []
    for name in ALGORITHMS:
        start = time.time()
        final_labels[name], model = fit_predict(name, best[name], X_pca, sample_idx)
        seconds = time.time() - start
        if name == "KMeans":
            kmeans = model
        scores[name] = evaluate(X_sample, final_labels[name])
        for config, params, s, secs in [("Baseline", BASELINES[name], baseline_rows[name], baseline_rows[name]["seconds"]),
                                        ("Tuned", best[name], scores[name], seconds)]:
            comparison.append({"Algorithm": name, "Configuration": config,
                               "Hyperparameters": params_text(params), "Clusters": s["n_clusters"],
                               "Silhouette": s["silhouette"], "Davies-Bouldin": s["davies_bouldin"],
                               "Calinski-Harabasz": s["calinski_harabasz"],
                               "Noise %": s["noise_pct"] if name == "DBSCAN" else np.nan,
                               "Smallest cluster %": s["smallest_cluster_pct"],
                               "Training time (s)": round(secs, 2)})
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(OUT_DIR / "comparison.csv", index=False)
    print(comparison.to_string(index=False))

    
    sample_df = df.iloc[sample_idx]
    profiles = pd.concat([cluster_profile(df, kmeans.labels_, "KMeans"),
                          cluster_profile(sample_df, final_labels["Agglomerative"], "Agglomerative"),
                          cluster_profile(sample_df, final_labels["DBSCAN"], "DBSCAN")], ignore_index=True)
    profiles.to_csv(OUT_DIR / "cluster_profiles.csv", index=False)

    plot_pca_2d(X_sample, final_labels, pca)
    plot_dendrogram(X_sample, best["Agglomerative"])

    
    save_pipeline(preprocessor, pca, kmeans)
    summary = {
        "rows": int(len(df)),
        "sample_size": SAMPLE_SIZE,
        "input_features": {"numeric": num_cols, "categorical": cat_cols, "boolean": bool_cols},
        "dropped_features": DROP_REASONS,
        "preprocessing": "numeric: median + StandardScaler | categorical: most frequent + OneHotEncoder "
                         "(min_frequency=1%) | boolean: most frequent, not scaled",
        "pca": {"variance_target": VARIANCE_TARGET, "n_components": int(pca.n_components_),
                "explained_variance": round(float(pca.explained_variance_ratio_.sum()), 4)},
        "selection_metric": "highest Silhouette (tie: lowest Davies-Bouldin) among valid results",
        "validity_rule": VALIDITY_RULE,
        "search_spaces": {
            "KMeans": {"n_clusters": K_VALUES, "init": KMEANS_INITS, "n_init": KMEANS_N_INITS},
            "Agglomerative": {"n_clusters": K_VALUES, "linkage": LINKAGES},
            "DBSCAN": {"eps": DBSCAN_EPS, "min_samples": DBSCAN_MIN_SAMPLES},
        },
        "baselines": BASELINES,
        "best": {name: {"params": best[name], "config": params_text(best[name]),
                        "silhouette": float(scores[name]["silhouette"]),
                        "davies_bouldin": float(scores[name]["davies_bouldin"]),
                        "calinski_harabasz": float(scores[name]["calinski_harabasz"])}
                 for name in ALGORITHMS},
        "selected_algorithm": "KMeans",
        "selection_reason": "near the best on every metric, highest Calinski-Harabasz, trained on all bookings, "
                            "most detailed segments, and the only one that can assign a new booking",
    }
    with open(OUT_DIR / "best_configs.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved the results in outputs/clustering/ and the model in artifacts/clustering_model.joblib")


if __name__ == "__main__":
    main()