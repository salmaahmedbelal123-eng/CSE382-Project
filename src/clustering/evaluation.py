import numpy as np
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

MIN_CLUSTER_SHARE = 0.05
MAX_NOISE_SHARE = 0.20
VALIDITY_RULE = "at least 2 clusters, every cluster >= 5% of the clustered bookings, noise <= 20%"


def evaluate(X, labels):
    labels = np.asarray(labels)
    keep = labels != -1
    clusters, sizes = np.unique(labels[keep], return_counts=True)

    result = {
        "n_clusters": len(clusters),
        "noise_pct": round(100 * (1 - keep.mean()), 2),
        "smallest_cluster_pct": round(100 * sizes.min() / keep.sum(), 2) if keep.sum() > 0 else 0,
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
    }
    if len(clusters) >= 2:
        result["silhouette"] = round(silhouette_score(X[keep], labels[keep]), 4)
        result["davies_bouldin"] = round(davies_bouldin_score(X[keep], labels[keep]), 4)
        result["calinski_harabasz"] = round(calinski_harabasz_score(X[keep], labels[keep]), 1)
    result["valid"] = bool(result["n_clusters"] >= 2
                           and result["smallest_cluster_pct"] >= 100 * MIN_CLUSTER_SHARE
                           and result["noise_pct"] <= 100 * MAX_NOISE_SHARE)
    return result


def pick_best(table):
    valid = table[table["valid"]]
    return valid.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).iloc[0]