
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.regression.common import ARTIFACTS_DIR, OUT_DIR, eval_metrics, load_regression_test

MODELS = {
    "Decision Tree": ("decision_tree_results.json", "dt_regressor_tuned.joblib"),
    "XGBoost": ("xgboost_results.json", "xgb_regressor_tuned.joblib"),
    #"KNN": ("knn_results.json", "knn_regressor_tuned.joblib"),
}


def plot_test_comparison(test_results):
    names = list(test_results)
    rmse = [test_results[m]["RMSE"] for m in names]
    r2 = [test_results[m]["R2"] for m in names]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(names, rmse, color="steelblue")
    axes[0].set_title("Test RMSE (lower is better)")
    axes[0].set_ylabel("RMSE (EUR)")
    axes[1].bar(names, r2, color="seagreen")
    axes[1].set_title("Test R² (higher is better)")
    axes[1].set_ylim(0, 1)
    for i in range(len(names)):
        axes[0].text(i, rmse[i], f"{rmse[i]:.2f}", ha="center", va="bottom")
        axes[1].text(i, r2[i], f"{r2[i]:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "test_comparison.png", dpi=150)
    plt.close(fig)


def plot_predicted_vs_actual(name, y_test, predictions, scores):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, predictions, s=8, alpha=0.25)
    biggest = max(y_test.max(), predictions.max())
    ax.plot([0, biggest], [0, biggest], "r--", label="perfect prediction")
    ax.set_title(f"{name} (tuned), test set: RMSE {scores['RMSE']:.2f}, R² {scores['R2']:.3f}")
    ax.set_xlabel("Actual ADR")
    ax.set_ylabel("Predicted ADR")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)


def main():

    val_rmse = {}
    for name, (results_file, _) in MODELS.items():
        with open(OUT_DIR / results_file) as f:
            val_rmse[name] = json.load(f)["tuned"]["val"]["RMSE"]
    selected = min(val_rmse, key=val_rmse.get)
    print(f"Selected by validation RMSE: {selected} ({val_rmse[selected]:.2f})")

    X_test, y_test = load_regression_test()
    test_results = {}
    for name, (_, artifact) in MODELS.items():
        pipe = joblib.load(ARTIFACTS_DIR / artifact)
        predictions = pipe.predict(X_test)
        test_results[name] = eval_metrics(y_test, predictions)
        if name == selected:
            selected_predictions = predictions

    with open(OUT_DIR / "test_results.json", "w") as f:
        json.dump(test_results, f, indent=2)

    final = {
        "task": "regression",
        "target": "ADR",
        "prediction_point": "booking time",
        "selected_model": selected,
        "selection_rule": "tuned model with the lowest validation RMSE",
        "artifact": "artifacts/" + MODELS[selected][1],
        "validation_rmse": val_rmse,
        "test": test_results[selected],
        "input_columns": list(X_test.columns),
    }
    with open(OUT_DIR / "final_model.json", "w") as f:
        json.dump(final, f, indent=2)

    plot_test_comparison(test_results)
    plot_predicted_vs_actual(selected, y_test, selected_predictions, test_results[selected])
    print(json.dumps(test_results, indent=2))


if __name__ == "__main__":
    main()

