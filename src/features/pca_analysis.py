
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
from src.features.pca import (choose_n_components, explained_variance_table, kaiser_count,
                              make_pca, plot_scree, top_loadings)
from src.preprocessing.feature_matrix import (PROPOSED_CLASSIFICATION_DROP_COLS,
                                              REGRESSION_DROP_COLS, build_preprocessor,
                                              split_columns)

OUT = ROOT_DIR / "outputs"
OUT.mkdir(exist_ok=True)
THRESHOLD = 0.95

TASKS = {
    "regression": {"target": "ADR", "drop": REGRESSION_DROP_COLS},
    "classification": {"target": "IsCanceled", "drop": PROPOSED_CLASSIFICATION_DROP_COLS},
}


def main():
    train = pd.read_csv(ROOT_DIR / "data" / "processed" / "train.csv")

    summary = []
    for task, cfg in TASKS.items():
        X = train.drop(columns=cfg["drop"])             
        assert cfg["target"] not in X.columns, "the target must never be an input"
        numeric, categorical, agents = split_columns(X)
        prep = build_preprocessor(numeric, categorical, agents)
        Z = prep.fit_transform(X)                       

        table = explained_variance_table(Z)
        k = choose_n_components(table, THRESHOLD)
        table.to_csv(OUT / f"pca_variance_{task}.csv", index=False)
        plot_scree(table, k, THRESHOLD, OUT / f"pca_scree_{task}.png")

        pca = make_pca(k).fit(Z)
        top_loadings(pca, prep.get_feature_names_out()).to_csv(
            OUT / f"pca_top_loadings_{task}.csv", index=False)

     
        summary.append({"task": task, "n_features_before_encoding": X.shape[1],
                        "n_features_after_encoding": Z.shape[1],
                        "k_90pct": choose_n_components(table, 0.90),
                        "k_95pct": k, "kaiser": kaiser_count(table)})

    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "pca_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
