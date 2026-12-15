import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="City Hotel System", layout="wide")

ROOT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
DATA_DIR = ROOT_DIR / "data" / "processed"

DROP_COLS = [
    "ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
    "AssignedRoomType", "BookingChanges", "DaysInWaitingList",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]

MODEL_REGISTRY = {
    "XGBoost": "xgb_regression_results.json",
    "Decision Tree": "dt_regression_results.json",
    "KNN": "knn_regression_results.json",
}

@st.cache_data
def load_data():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    feature_df = train_df.drop(columns=[c for c in DROP_COLS if c in train_df.columns])
    return train_df, val_df, test_df, feature_df

@st.cache_data
def load_json(filename: str):
    path = OUTPUTS_DIR / filename
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None

# --- SIDEBAR NAVIGATION (3 MAIN PROJECT TASKS) ---
st.sidebar.title("City Hotel (H2) ML")
st.sidebar.caption("CSE382 End-to-End Project")

task = st.sidebar.radio(
    "Select Task",
    ["Regression", "Classification", "Clustering"],
)

# TASK 1: REGRESSION

if task == "Regression":
    st.title("Regression — Hotel ADR Analysis & Evaluation")
    st.caption("Model comparison, hyperparameter tuning, and leakage audit.")

    sel_col1, sel_col2 = st.columns(2)
    with sel_col1:
        selected_model = st.selectbox(
            "1. Choose Regression Model",
            ["XGBoost", "Decision Tree", "KNN"],
        )
    with sel_col2:
        selected_stage = st.radio(
            "2. Choose Configuration",
            ["Tuned", "Baseline"],
            horizontal=True,
        )
    train_df, val_df, test_df, feature_df = load_data()
    active_res = load_json(MODEL_REGISTRY[selected_model])
    test_res = load_json("test_regression_results.json")

    # Show validation metrics for the currently selected model & stage
    stage_key = selected_stage.lower()
    st.subheader(f"{selected_model} ({selected_stage}) — Validation Metrics")
    if active_res and stage_key in active_res and "val" in active_res[stage_key]:
        m = active_res[stage_key]["val"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE", f"€{m['MAE']:.2f}")
        c2.metric("MSE", f"{m['MSE']:.2f}")
        c3.metric("RMSE", f"€{m['RMSE']:.2f}")
        c4.metric("R²", f"{m['R2']:.4f}")
    else:
        st.warning(f"Results file `{MODEL_REGISTRY[selected_model]}` not found in `outputs/`.")

    st.divider()
    tab_comp, tab_tune, tab_data = st.tabs([
        "Model Comparison",
        "Hyperparameter Tuning",
        "Dataset & Leakage Audit",
    ])

    # --- TAB 1: MODEL COMPARISON ---
    with tab_comp:
        st.subheader("Baseline vs. Tuned (Validation Set)")
        rows = []
        for model_name, json_file in MODEL_REGISTRY.items():
            res = load_json(json_file)
            if res:
                for stg in ["baseline", "tuned"]:
                    if stg in res and "val" in res[stg]:
                        val_m = res[stg]["val"]
                        rows.append({
                            "Model": model_name,
                            "Stage": stg.capitalize(),
                            "MAE": round(val_m["MAE"], 3),
                            "MSE": round(val_m["MSE"], 3),
                            "RMSE": round(val_m["RMSE"], 3),
                            "R²": round(val_m["R2"], 4),
                        })
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.info("No validation result JSON files found in `outputs/`.")
        st.subheader("Final Untouched Test Set Results")
        if test_res:
            st.dataframe(pd.DataFrame(test_res).T.round(4), width="stretch")
            st.success("Selected Deployed Model: **XGBoost (Tuned)** — lowest Test RMSE (€15.05) and highest Test R² (0.869).")

    # --- TAB 2: HYPERPARAMETER TUNING ---
    with tab_tune:
        st.subheader(f"Hyperparameter Tuning — {selected_model}")
        if active_res and "tuned" in active_res:
            st.write(f"**Optimization Metric:** `{active_res.get('optimization_metric', 'N/A')}`")
            st.write(f"**Tuning Time:** `{active_res['tuned'].get('tuning_time_sec', 'N/A')} sec`")
            st.markdown("**Best Hyperparameters:**")
            st.json(active_res["tuned"].get("best_params", {}))
            st.markdown("**Search Space:**")
            st.json(active_res.get("search_space", {}))
        else:
            st.warning(f"Results file `{MODEL_REGISTRY[selected_model]}` not found in `outputs/`.")

    # --- TAB 3: DATASET & LEAKAGE AUDIT ---
    with tab_data:
        st.subheader("Processed Dataset Splits")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Train Rows", f"{len(train_df):,}")
        c2.metric("Validation Rows", f"{len(val_df):,}")
        c3.metric("Test Rows", f"{len(test_df):,}")
        c4.metric("Active Features", len(feature_df.columns))
        st.markdown("**Dropped Leakage / Post-Booking Columns:**")
        st.code(", ".join(DROP_COLS))
        st.markdown("**Sample Training Data (Active Features + ADR):**")
        st.dataframe(train_df[list(feature_df.columns) + ["ADR"]].head(10), width="stretch")


# TASK 2: CLASSIFICATION (FOR TEAMMATES)
elif task == "Classification":
    st.title("Classification — Booking Cancellation (`IsCanceled`)")
    st.info("This section is ready for the Classification team to connect their metrics and results.")
    st.markdown("""
    **To integrate Classification here:**
    1. Load classification validation and test results from `outputs/`.
    2. Display Baseline vs. Tuned metrics (Accuracy, Precision, Recall, F1, ROC-AUC).
    """)


# TASK 3: CLUSTERING (FOR TEAMMATES)
elif task == "Clustering":
    st.title("Clustering — Customer & Booking Segments")
    st.info("This section is ready for the Clustering team to connect their algorithms and metrics.")
    st.markdown("""
    **To integrate Clustering here:**
    1. Display Baseline vs. Optimized Silhouette Score & Davies-Bouldin Index.
    2. Display cluster interpretations and summaries.
    """)