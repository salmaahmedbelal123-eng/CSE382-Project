"""CSE382 City Hotel (H2) - end-to-end application.

Run from the project root:
    streamlit run app.py

Pages: dataset & analysis, regression (ADR), classification (IsCanceled), clustering.
Predictions load the SAVED pipelines from artifacts/ (no retraining when the app starts).
"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
from src.preprocessing.feature_matrix import CLASSIFICATION_DROP_COLS, REGRESSION_DROP_COLS

st.set_page_config(page_title="City Hotel System", layout="wide")

OUTPUTS_DIR = ROOT_DIR / "outputs"
CLS_DIR = OUTPUTS_DIR / "classification"
CLU_DIR = OUTPUTS_DIR / "clustering"
REG_DIR = OUTPUTS_DIR / "regression"
PCA_DIR = OUTPUTS_DIR / "pca"
FIG_DIR = OUTPUTS_DIR / "eda"
DATA_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

REG_RESULTS = {
    "XGBoost": "xgboost_results.json",
    "Decision Tree": "decision_tree_results.json",
    "KNN": "knn_results.json",
}
REG_ARTIFACTS = {"XGBoost": "xgb_regressor", "Decision Tree": "dt_regressor", "KNN": "knn_regressor"}

# Search spaces of the classification tuning scripts (src/classification/tune.py).
CLS_SEARCH_SPACES = {
    "logistic_regression": {"tuner": "GridSearchCV (3-fold CV, F1)",
                            "space": {"C": [0.01, 0.1, 1.0, 10.0], "class_weight": [None, "balanced"],
                                      "solver": ["lbfgs", "liblinear"]}},
    "decision_tree": {"tuner": "RandomizedSearchCV, 40 combinations (3-fold CV, F1)",
                      "space": {"max_depth": [5, 8, 10, 13, 15, 20, 25, None],
                                "min_samples_split": [2, 5, 10, 20, 50],
                                "min_samples_leaf": [1, 2, 5, 10, 20, 50],
                                "criterion": ["gini", "entropy"], "class_weight": [None, "balanced"]}},
    "random_forest": {"tuner": "Optuna TPE, 20 trials (3-fold CV, F1)",
                      "space": {"n_estimators": "100-350 (step 50)", "max_depth": [None, 8, 15, 25],
                                "min_samples_split": "2-12", "min_samples_leaf": "1-6",
                                "max_features": ["sqrt", "log2"], "class_weight": [None, "balanced"]}},
    "hist_gradient_boosting": {"tuner": "Optuna TPE, 25 trials (3-fold CV, F1)",
                               "space": {"learning_rate": "0.02-0.3 (log)", "max_iter": "100-500 (step 50)",
                                         "max_leaf_nodes": "15-63", "min_samples_leaf": "10-100",
                                         "l2_regularization": "0.0001-10 (log)",
                                         "class_weight": [None, "balanced"]}},
}


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
@st.cache_data
def load_splits():
    return tuple(pd.read_csv(DATA_DIR / f"{n}.csv") for n in ["train", "val", "test"])


@st.cache_data
def load_json(path):
    path = Path(path)
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_csv(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def show_image(path, caption=None):
    path = Path(path)
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.caption(f"Figure `{path.relative_to(ROOT_DIR)}` not found yet.")


def missing_file(path, command):
    st.warning(f"`{Path(path).relative_to(ROOT_DIR)}` not found. Create it with:")
    st.code(command)


def artifact_table(rows):
    """rows: list of (name, artifact file). Shows whether each saved pipeline exists."""
    table = [{"Pipeline": name, "File": f"artifacts/{f}",
              "Status": "saved" if (ARTIFACTS_DIR / f).exists() else "missing"} for name, f in rows]
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")


def pretty(name):
    return name.replace("_", " ").title()


@st.cache_data
def form_options():
    """Choices for the booking form, taken from the TRAINING split."""
    train = load_splits()[0]
    opts = {c: sorted(train[c].dropna().unique().tolist()) for c in
            ["Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType", "DepositType",
             "CustomerType"]}
    opts["Country"] = train["Country"].value_counts().index.tolist()
    opts["Agent"] = [int(a) for a in train["Agent"].value_counts().index]
    return opts


def booking_form(key, include_adr):
    """A booking as it is known at booking time. Returns a dict, or None until submitted."""
    o = form_options()
    with st.form(key):
        st.markdown("**Stay**")
        c1, c2, c3, c4 = st.columns(4)
        arrival = c1.date_input("Arrival date", value=date(2017, 8, 15), key=f"{key}_arr")
        lead_time = c2.number_input("Lead time (days before arrival)", 0, 800, 60, key=f"{key}_lt")
        weekend = c3.number_input("Weekend nights", 0, 20, 1, key=f"{key}_we")
        week = c4.number_input("Week nights", 0, 50, 2, key=f"{key}_wk")

        st.markdown("**Guests**")
        c1, c2, c3, c4 = st.columns(4)
        adults = c1.number_input("Adults", 0, 10, 2, key=f"{key}_ad")
        children = c2.number_input("Children", 0, 10, 0, key=f"{key}_ch")
        babies = c3.number_input("Babies", 0, 2, 0, key=f"{key}_ba")
        country = c4.selectbox("Country", ["Unknown"] + o["Country"],
                               index=1 + o["Country"].index("PRT"), key=f"{key}_co")

        st.markdown("**Booking**")
        c1, c2, c3, c4 = st.columns(4)
        segment = c1.selectbox("Market segment", o["MarketSegment"],
                               index=o["MarketSegment"].index("Online TA"), key=f"{key}_ms")
        channel = c2.selectbox("Distribution channel", o["DistributionChannel"],
                               index=o["DistributionChannel"].index("TA/TO"), key=f"{key}_dc")
        customer = c3.selectbox("Customer type", o["CustomerType"],
                                index=o["CustomerType"].index("Transient"), key=f"{key}_ct")
        deposit = c4.selectbox("Deposit type", o["DepositType"], key=f"{key}_dt")

        c1, c2, c3, c4 = st.columns(4)
        room = c1.selectbox("Reserved room type", o["ReservedRoomType"], key=f"{key}_rt")
        meal = c2.selectbox("Meal", o["Meal"], key=f"{key}_me")
        agent = c3.selectbox("Agent", ["No agent"] + o["Agent"], index=1, key=f"{key}_ag")
        company = c4.checkbox("Booked through a company", key=f"{key}_cp")

        st.markdown("**Customer history**")
        c1, c2, c3, c4 = st.columns(4)
        repeated = c1.checkbox("Repeated guest", key=f"{key}_rg")
        prev_cancel = c2.number_input("Previous cancellations", 0, 30, 0, key=f"{key}_pc")
        prev_ok = c3.number_input("Previous bookings not canceled", 0, 80, 0, key=f"{key}_pn")
        adr = c4.number_input("Average daily rate (EUR)", 0.0, 1000.0, 100.0, key=f"{key}_adr") \
            if include_adr else None

        submitted = st.form_submit_button("Predict", type="primary")
    if not submitted:
        return None

    booking = {
        "LeadTime": lead_time,
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": arrival.strftime("%B"),
        "ArrivalDateWeekNumber": arrival.isocalendar()[1],
        "ArrivalDateDayOfMonth": arrival.day,
        "StaysInWeekendNights": weekend,
        "StaysInWeekNights": week,
        "Adults": adults,
        "Children": float(children),
        "Babies": babies,
        "Meal": meal,
        "Country": None if country == "Unknown" else country,
        "MarketSegment": segment,
        "DistributionChannel": channel,
        "IsRepeatedGuest": int(repeated),
        "PreviousCancellations": prev_cancel,
        "PreviousBookingsNotCanceled": prev_ok,
        "ReservedRoomType": room,
        "DepositType": deposit,
        "Agent": None if agent == "No agent" else float(agent),
        "CustomerType": customer,
        "has_company": int(company),
    }
    if include_adr:
        booking["ADR"] = adr
    if weekend + week == 0 or adults + children + babies == 0:
        st.error("A booking needs at least one night and one guest (such bookings were removed in cleaning).")
        return None
    return booking


# ----------------------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------------------
st.sidebar.title("City Hotel System")
st.sidebar.caption("CSE382 End-to-End Project")
page = st.sidebar.radio("Select page", ["Dataset & Analysis", "Regression (ADR)",
                                        "Classification (IsCanceled)", "Clustering"])
st.sidebar.divider()
st.sidebar.caption("Prediction point for both supervised tasks: the moment the booking is made.")

train_df, val_df, test_df = load_splits()


# ========================================================================================
# PAGE 1: DATASET & ANALYSIS
# ========================================================================================
if page == "Dataset & Analysis":
    st.title("Dataset & Analysis — City Hotel (H2)")
    log = load_csv(FIG_DIR / "cleaning_steps.csv")

    c1, c2, c3, c4, c5 = st.columns(5)
    if log is not None:
        c1.metric("Original bookings", f"{int(log['rows_left'].iloc[0]):,}")
        c2.metric("After cleaning", f"{int(log['rows_left'].iloc[-1]):,}")
    c3.metric("Train / Val / Test", f"{len(train_df):,} / {len(val_df):,} / {len(test_df):,}")
    c4.metric("Cancellation rate (train)", f"{train_df['IsCanceled'].mean():.1%}")
    c5.metric("Median ADR (train)", f"€{train_df['ADR'].median():.2f}")

    tab_clean, tab_eda, tab_leak = st.tabs(["Cleaning & split", "EDA figures", "Leakage audit"])
    with tab_clean:
        st.subheader("Cleaning steps (rule-based, before the split)")
        if log is not None:
            st.dataframe(log, hide_index=True, width="stretch")
        st.subheader("Train / validation / test split")
        st.markdown("Stratified on `IsCanceled`, 70 / 15 / 15, seed 42 (`src/data/split.py`). "
                    "The test set is used once, for the final evaluation only.")
        checks = load_csv(FIG_DIR / "variable_overview.csv")
        if checks is not None:
            st.subheader("Variable overview (raw data)")
            st.dataframe(checks, width="stretch")
    with tab_eda:
        figures = sorted(p.name for p in FIG_DIR.glob("*.png"))
        if figures:
            choice = st.selectbox("Figure", figures)
            show_image(FIG_DIR / choice)
        else:
            missing_file(FIG_DIR, "python main.py analyze --figures")
    with tab_leak:
        c1, c2 = st.columns(2)
        c1.markdown("**Dropped for regression (ADR)**")
        c1.code("\n".join(REGRESSION_DROP_COLS))
        c2.markdown("**Dropped for classification (IsCanceled)**")
        c2.code("\n".join(CLASSIFICATION_DROP_COLS))
        audit = ROOT_DIR / "docs" / "leakage_audit.md"
        if audit.exists():
            st.markdown(audit.read_text(encoding="utf-8"))


# ========================================================================================
# PAGE 2: REGRESSION
# ========================================================================================
elif page == "Regression (ADR)":
    st.title("Regression — Average Daily Rate (ADR)")
    final = load_json(REG_DIR / "final_model.json")
    if final:
        t = final["test"]
        st.success(f"Deployed model: **{final['selected_model']}** — chosen by "
                   f"{final['selection_rule']}. Test set: RMSE €{t['RMSE']:.2f}, "
                   f"MAE €{t['MAE']:.2f}, R² {t['R2']:.3f}.")

    tab_pred, tab_comp, tab_tune, tab_pca, tab_art = st.tabs(
        ["Predict ADR", "Model comparison", "Hyperparameter tuning", "PCA", "Saved models"])

    with tab_pred:
        st.markdown("Enter a booking as it is known **when it is made**. "
                    "The deployed pipeline is loaded from `artifacts/` (no retraining).")
        booking = booking_form("reg_form", include_adr=False)
        if booking:
            try:
                from src.inference.regression import predict_adr
                value = predict_adr(booking)["predicted_adr"].iloc[0]
                nights = booking["StaysInWeekendNights"] + booking["StaysInWeekNights"]
                c1, c2 = st.columns(2)
                c1.metric("Predicted average daily rate", f"€{value:,.2f}")
                c2.metric(f"Estimated total for {nights} night(s)", f"€{value * nights:,.2f}")
                if final:
                    st.caption(f"Model: {final['selected_model']}. Typical error on the test set: "
                               f"±€{final['test']['MAE']:.2f} (MAE).")
            except Exception as e:
                st.error(f"Could not load the regression model: {e}")
                st.code("python -m src.regression.xgboost_model\npython -m src.regression.evaluate")

    with tab_comp:
        st.subheader("Baseline vs tuned (validation set)")
        rows = []
        for model_name, json_file in REG_RESULTS.items():
            res = load_json(REG_DIR / json_file)
            for stage in ["baseline", "tuned"]:
                if res and stage in res:
                    v, cv = res[stage]["val"], res[stage]["cv"]
                    rows.append({"Model": model_name, "Stage": stage.capitalize(),
                                 "CV RMSE": round(cv["RMSE"], 3), "Val MAE": round(v["MAE"], 3),
                                 "Val RMSE": round(v["RMSE"], 3), "Val R²": round(v["R2"], 4)})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            missing_file(REG_DIR / "xgboost_results.json", "python -m src.regression.xgboost_model")
        st.subheader("Final test set (tuned models, evaluated once)")
        test_res = load_json(REG_DIR / "test_results.json")
        if test_res:
            st.dataframe(pd.DataFrame(test_res).T.round(4), width="stretch")
            c1, c2 = st.columns(2)
            with c1:
                show_image(REG_DIR / "test_comparison.png")
            with c2:
                show_image(REG_DIR / "predicted_vs_actual.png")
        else:
            missing_file(REG_DIR / "test_results.json", "python -m src.regression.evaluate")

    with tab_tune:
        model = st.selectbox("Model", list(REG_RESULTS), key="reg_tune_model")
        res = load_json(REG_DIR / REG_RESULTS[model])
        if res and "tuned" in res:
            c1, c2 = st.columns(2)
            c1.write(f"**Optimization metric:** `{res.get('optimization_metric', 'N/A')}` (5-fold CV on train)")
            c2.write(f"**Tuning time:** `{res['tuned'].get('tuning_time_sec', 'N/A')} s`")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Best configuration**")
                st.json(res["tuned"].get("best_params", {}))
            with c2:
                st.markdown("**Search space**")
                st.json(res.get("search_space", {}))
        else:
            missing_file(REG_DIR / REG_RESULTS[model], "python -m src.regression.<model script>")

    with tab_pca:
        st.subheader("Original features vs PCA (K-NN and Decision Tree)")
        comp = load_csv(PCA_DIR / "regression_pca_comparison.csv")
        if comp is not None:
            st.dataframe(comp.round(3), hide_index=True, width="stretch")
        summary = load_csv(PCA_DIR / "pca_summary.csv")
        if summary is not None:
            st.markdown("**Number of components kept** (fitted on the training set only)")
            st.dataframe(summary, hide_index=True, width="stretch")
        show_image(PCA_DIR / "cumulative_variance.png", "Cumulative explained variance (training set)")

    with tab_art:
        st.markdown("Pipelines are trained by the scripts below and loaded by the app.")
        artifact_table([(f"{m} (tuned)", f"{REG_ARTIFACTS[m]}_tuned.joblib") for m in REG_RESULTS])
        st.code("python -m src.regression.decision_tree\npython -m src.regression.xgboost_model\n"
                "python -m src.regression.knn_regressor\npython -m src.regression.evaluate")


# ========================================================================================
# PAGE 3: CLASSIFICATION
# ========================================================================================
elif page == "Classification (IsCanceled)":
    st.title("Classification — Will the booking be canceled? (`IsCanceled`)")
    final = load_json(CLS_DIR / "final_model.json")
    if final:
        t = final["test"]
        st.success(f"Deployed model: **{pretty(final['selected_model'])} (tuned)** — chosen by "
                   f"{final['selection_rule']}. Test set: F1 {t['f1']:.3f}, recall {t['recall']:.3f}, "
                   f"precision {t['precision']:.3f}, ROC-AUC {t['roc_auc']:.3f}, accuracy {t['accuracy']:.3f}.")

    tab_pred, tab_comp, tab_tune, tab_rep, tab_base, tab_art = st.tabs(
        ["Predict cancellation", "Model comparison", "Hyperparameter tuning", "PCA & LDA",
         "Baseline details", "Saved models"])

    with tab_pred:
        st.markdown("Enter a booking as it is known **when it is made**. "
                    "The deployed pipeline is loaded from `artifacts/` (no retraining).")
        booking = booking_form("cls_form", include_adr=True)
        if booking:
            try:
                from src.inference.classification import predict_cancellation
                r = predict_cancellation(booking).iloc[0]
                c1, c2 = st.columns(2)
                c1.metric("Prediction", r["label"])
                c2.metric("Probability of cancellation", f"{r['cancel_probability']:.1%}")
                st.progress(float(r["cancel_probability"]))
                if final:
                    st.caption(f"Decision threshold {final['decision_threshold']}. The model catches "
                               f"{final['test']['recall']:.0%} of cancellations on the test set; "
                               f"{final['test']['precision']:.0%} of its 'Canceled' warnings are right.")
            except Exception as e:
                st.error(f"Could not load the classification model: {e}")
                st.code("python -m src.classification.finalize")

    with tab_comp:
        table = load_csv(CLS_DIR / "final_comparison.csv")
        if table is not None:
            st.subheader("Baseline vs tuned (validation set) and final test set")
            show = table.copy()
            show["model"] = show["model"].map(pretty)
            cols = ["model", "version", "tuner", "cv_f1", "val_accuracy", "val_precision", "val_recall",
                    "val_f1", "val_roc_auc", "test_accuracy", "test_f1", "test_roc_auc"]
            st.dataframe(show[cols].round(4), hide_index=True, width="stretch")
            st.caption("Test scores are computed once, after the model was chosen on validation F1. "
                       "Baseline rows have no test score: only tuned models are final candidates.")
            c1, c2 = st.columns(2)
            with c1:
                show_image(CLS_DIR / "baseline_vs_tuned_f1.png")
            with c2:
                show_image(CLS_DIR / "test_confusion_matrix.png")
        else:
            missing_file(CLS_DIR / "final_comparison.csv",
                         "python -m src.classification.tune\npython -m src.classification.finalize")

    with tab_tune:
        table = load_csv(CLS_DIR / "final_comparison.csv")
        model = st.selectbox("Model", list(CLS_SEARCH_SPACES), format_func=pretty, key="cls_tune_model")
        spec = CLS_SEARCH_SPACES[model]
        st.write(f"**Tuner:** {spec['tuner']}  |  **Optimization metric:** F1 (class 1 = canceled)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Best configuration**")
            if table is not None:
                row = table[(table["model"] == model) & (table["version"] == "tuned")]
                if len(row):
                    st.code(row["best_params"].iloc[0])
                    st.write(f"CV F1: **{row['cv_f1'].iloc[0]:.4f}** | validation F1: "
                             f"**{row['val_f1'].iloc[0]:.4f}**")
        with c2:
            st.markdown("**Search space**")
            st.json(spec["space"])

    with tab_rep:
        st.subheader("Original features vs PCA vs LDA (same models, same data)")
        rep = load_csv(CLS_DIR / "representation_comparison.csv")
        if rep is not None:
            show = rep.copy()
            show["model"] = show["model"].map(pretty)
            st.dataframe(show[["model", "representation", "n_features", "cv_f1", "val_f1",
                               "val_roc_auc", "val_accuracy"]].round(4), hide_index=True, width="stretch")
            st.caption("LDA keeps 1 component (the maximum for 2 classes); PCA keeps the smallest k that "
                       "explains 95% of the variance on the training set. Both are fitted inside the pipeline.")
            c1, c2 = st.columns(2)
            with c1:
                show_image(CLS_DIR / "representation_comparison.png")
            with c2:
                show_image(CLS_DIR / "lda_scores.png")
        else:
            missing_file(CLS_DIR / "representation_comparison.csv",
                         "python -m src.classification.compare_representations")

    with tab_base:
        base = load_csv(CLS_DIR / "baseline_results.csv")
        if base is not None:
            st.subheader("Untuned models: training vs validation (overfitting check)")
            st.dataframe(base, hide_index=True, width="stretch")
        else:
            missing_file(CLS_DIR / "baseline_results.csv", "python -m src.classification.train")

    with tab_art:
        st.markdown("The deployed pipeline is created by `finalize` and loaded by the app.")
        artifact_table([("Deployed classifier (preprocessing + tuned model)", "classification_model.joblib"),
                        ("Preprocessing + LDA", "lda_classification_pipeline.joblib")])
        st.code("python -m src.classification.train\npython -m src.classification.tune\n"
                "python -m src.classification.finalize\n"
                "python -m src.classification.compare_representations")


# ========================================================================================
# PAGE 4: CLUSTERING
# ========================================================================================
elif page == "Clustering":
    st.title("Clustering — Customer & Booking Segments")
    summary = load_json(CLU_DIR / "best_configs.json")
    if summary is None:
        missing_file(CLU_DIR / "best_configs.json", "python main.py cluster")
        st.stop()
    best_km = summary["best"]["KMeans"]
    st.success(f"Selected: **{summary['selected_algorithm']}** ({best_km['config']}). "
               f"Silhouette {best_km['silhouette']}, Davies-Bouldin {best_km['davies_bouldin']}, "
               f"Calinski-Harabasz {best_km['calinski_harabasz']}. Reason: {summary['selection_reason']}. "
               "Results are read from `outputs/clustering/` (nothing is re-run when the app opens).")

    tab_seg, tab_feat, tab_comp, tab_tune, tab_vis, tab_prof, tab_art = st.tabs(
        ["Find a booking's segment", "Features & PCA", "Baseline vs tuned", "Hyperparameter tuning",
         "Cluster plots", "Segment profiles", "Saved model"])
    profiles = load_csv(CLU_DIR / "cluster_profiles.csv")

    with tab_seg:
        feats = summary["input_features"]
        st.markdown("Enter a booking. The saved pipeline (`artifacts/`: preprocessing + PCA + K-Means) puts it in "
                    "the nearest segment. Only these inputs are used: "
                    + ", ".join(f"`{c}`" for c in feats["numeric"] + feats["categorical"] + feats["boolean"])
                    + " (HasChildren = children or babies > 0).")
        booking = booking_form("clu_form", include_adr=True)
        if booking:
            try:
                from src.inference.clustering import assign_segment, describe_segments
                r = assign_segment(booking).iloc[0]
                seg = int(r["segment"])
                km = profiles[profiles["algorithm"] == "KMeans"]
                words = describe_segments(km)
                row = km[km["cluster"] == seg].iloc[0]
                st.metric("Segment", f"Segment {seg}: {words[seg]}")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Share of all bookings", f"{row['share_pct']:.0f}%")
                c2.metric("Typical lead time", f"{row['lead_time']:.0f} days")
                c3.metric("Typical stay", f"{row['total_nights']:.1f} nights")
                c4.metric("Typical price", f"{row['adr']:.0f} EUR/night")
                st.caption(f"Cancellation rate in this segment: {row['cancel_rate']:.0%} "
                           "(described only: cancellations were never used to build the segments).")
            except Exception as e:
                st.error(f"Could not load the clustering model: {e}")
                st.code("python main.py cluster --model-only")

    with tab_feat:
        st.subheader("Features removed from the clustering inputs")
        st.dataframe(pd.DataFrame(list(summary["dropped_features"].items()), columns=["Column", "Reason"]),
                     hide_index=True, width="stretch")
        st.markdown(f"**Preprocessing:** {summary['preprocessing']}")
        pca_info = summary["pca"]
        st.markdown(f"**PCA:** {pca_info['n_components']} components keep {pca_info['explained_variance']:.1%} "
                    f"of the variance (target {pca_info['variance_target']:.0%}). All three algorithms use this "
                    "same PCA data.")

    with tab_comp:
        comp = load_csv(CLU_DIR / "comparison.csv")
        if comp is not None:
            st.subheader("Each algorithm: baseline vs best tuned setting")
            st.dataframe(comp, hide_index=True, width="stretch")
            st.caption(f"All scores are on the same {summary['sample_size']:,}-booking sample. Silhouette and "
                       "Calinski-Harabasz: higher is better; Davies-Bouldin: lower is better. DBSCAN noise is left "
                       "out of the scores. Best = " + summary["selection_metric"] + "; valid = "
                       + summary["validity_rule"] + ".")
        else:
            missing_file(CLU_DIR / "comparison.csv", "python main.py cluster")

    with tab_tune:
        algo = st.selectbox("Algorithm", ["KMeans", "Agglomerative", "DBSCAN"], key="clu_tune_algo")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Baseline**")
            st.code(", ".join(f"{k}={v}" for k, v in summary["baselines"][algo].items()))
            st.markdown("**Best configuration**")
            st.code(summary["best"][algo]["config"])
            st.markdown("**Search space**")
            st.json(summary["search_spaces"][algo])
        grid = load_csv(CLU_DIR / "tuning_results.csv")
        if grid is not None:
            grid = grid[grid["algorithm"] == algo].sort_values("silhouette", ascending=False)
            st.markdown(f"**All {len(grid)} configurations tried** (sorted by Silhouette; "
                        "`valid` = passes the validity rule)")
            st.dataframe(grid, hide_index=True, width="stretch")

    with tab_vis:
        show_image(CLU_DIR / "pca_2d_clusters.png",
                   "Tuned clusters on the first two principal components (10,000-booking sample)")
        show_image(CLU_DIR / "agglomerative_dendrogram.png",
                   "Dendrogram of the tuned agglomerative clustering (10,000-booking sample)")

    with tab_prof:
        if profiles is not None:
            algo = st.selectbox("Algorithm", ["KMeans", "Agglomerative", "DBSCAN"], key="clu_prof_algo")
            from src.inference.clustering import describe_segments
            show = profiles[profiles["algorithm"] == algo].drop(columns="algorithm").copy()
            show.insert(1, "description", show["cluster"].map(describe_segments(show)))
            st.dataframe(show, hide_index=True, width="stretch")
            st.caption("special_requests, parking, top_market_segment, non_refund and cancel_rate describe the "
                       "clusters only; they were not used to build them or to choose their settings.")
        else:
            missing_file(CLU_DIR / "cluster_profiles.csv", "python main.py cluster")

    with tab_art:
        st.markdown("Result files in `outputs/clustering/` are in git, so the app shows them without "
                    "re-running anything. The model file is not in git: recreate it in a few seconds from the "
                    "saved best settings (no tuning), or re-run the whole task (about 3-4 minutes).")
        artifact_table([("Segment model (preprocessing + PCA + tuned K-Means)", "clustering_model.joblib")])
        st.code("python main.py cluster --model-only    # model only, from the saved best settings\n"
                "python main.py cluster                  # the whole clustering task")
