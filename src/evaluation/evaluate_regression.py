import json
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load untouched test set
test_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "test.csv")

TARGET = "ADR"
DROP_COLS = [
    c for c in [
        "ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
        "AssignedRoomType", "BookingChanges", "DaysInWaitingList",
        "RequiredCarParkingSpaces", "TotalOfSpecialRequests"
    ]
    if c in test_df.columns
]

X_test = test_df.drop(columns=DROP_COLS)
y_test = test_df[TARGET]

# 2. Load tuned pipelines
models = {
    "Decision Tree (Tuned)": joblib.load(ARTIFACTS_DIR / "dt_regressor_tuned.joblib"),
    "XGBoost (Tuned)": joblib.load(ARTIFACTS_DIR / "xgb_regressor_tuned.joblib"),
}

def eval_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }

results = {}
predictions = {}

for name, pipe in models.items():
    preds = pipe.predict(X_test)
    predictions[name] = preds
    results[name] = eval_metrics(y_test, preds)

# Save test metrics JSON
with open(OUTPUTS_DIR / "test_regression_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("   Final Test Set Results :  ")
print(json.dumps(results, indent=2))

# 3. Plot 1: Model Comparison (RMSE & R2)
names = list(results.keys())
rmses = [results[m]["RMSE"] for m in names]
r2s = [results[m]["R2"] for m in names]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(names, rmses, color=["#4C72B0", "#55A868"])
axes[0].set_title("Test RMSE (Lower is Better)")
axes[0].set_ylabel("RMSE (EUR)")
for i, v in enumerate(rmses):
    axes[0].text(i, v + 0.3, f"{v:.2f}", ha="center", fontweight="bold")

axes[1].bar(names, r2s, color=["#4C72B0", "#55A868"])
axes[1].set_title("Test R² (Higher is Better)")
axes[1].set_ylabel("R² Score")
axes[1].set_ylim(0, 1.0)
for i, v in enumerate(r2s):
    axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "regression_models_comparison.png", dpi=150)
plt.close()

# 4. Plot 2: Predicted vs Actual
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
max_val = max(y_test.max(), max(p.max() for p in predictions.values()))
for ax, (name, preds) in zip(axes, predictions.items()):
    ax.scatter(y_test, preds, alpha=0.25, s=10)
    ax.plot([0, max_val], [0, max_val], "r--", lw=1.5, label="Perfect Prediction")
    ax.set_title(f"{name}\nRMSE={results[name]['RMSE']:.2f}, R²={results[name]['R2']:.3f}")
    ax.set_xlabel("Actual ADR")
    ax.set_ylabel("Predicted ADR")
    ax.legend()

plt.tight_layout()
plt.savefig(PLOTS_DIR / "regression_(predicted_vs_actual).png", dpi=150)
plt.close()

# 5. Plot 3: Residuals vs Predicted
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, preds) in zip(axes, predictions.items()):
    residuals = y_test - preds
    ax.scatter(preds, residuals, alpha=0.25, s=10)
    ax.axhline(0, color="r", linestyle="--", lw=1.5)
    ax.set_title(f"{name} — Residuals")
    ax.set_xlabel("Predicted ADR")
    ax.set_ylabel("Residual (Actual - Predicted)")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "regression_residuals.png", dpi=150)
plt.close()

print(f"\nPlots saved to: {PLOTS_DIR}")