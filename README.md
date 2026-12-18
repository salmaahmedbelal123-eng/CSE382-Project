# City Hotel Booking Demand: Regression, Classification and Clustering

CSE382 Introduction to Machine Learning, end-to-end project on the City Hotel dataset (H2.csv).

- **Regression:** predict `ADR` (average daily rate)
- **Classification:** predict `IsCanceled`
- **Clustering:** find booking segments (K-Means, Agglomerative, DBSCAN)

GitHub repository: https://github.com/salmaahmedbelal123-eng/CSE382-Project
Submitted commit: `<add the commit SHA here>`

## Setup
```bash
pip install -r requirements.txt
```
Put `H2.csv` in `data/raw/` (download link in `config.yaml`). Fixed seed = 42 everywhere.
Run every command from the project root.

## How to run (in this order)
```bash
# 1. data
python -m src.preprocessing.clean          # data/raw/H2.csv -> data/interim/cleaned.csv (53,040 rows)
python -m src.data.split                   # -> data/processed/train.csv, val.csv, test.csv (70/15/15)
python main.py analyze --figures           # dataset summary + EDA figures in outputs/eda/

# 2. regression (ADR)
python -m src.regression.decision_tree
python -m src.regression.xgboost_model
python -m src.regression.knn_regressor
python -m src.regression.evaluate          # choose by validation RMSE, test once

# 3. PCA
python -m src.features.pca_analysis        # how many components (95% of the variance)
python -m src.features.pca_comparison      # regression with and without PCA

# 4. classification (IsCanceled)
python -m src.classification.train                    # 4 baseline models
python -m src.classification.tune                     # tune the 4 models
python -m src.classification.finalize                 # choose by validation F1, test once, save the model
python -m src.classification.compare_representations  # original vs PCA vs LDA features

# 5. clustering
python main.py cluster                     # the whole clustering task (a few minutes)
python main.py cluster --model-only        # only rebuild the model from the saved best settings

# 6. application (loads the saved models from artifacts/)
streamlit run app.py
```
The trained models in `artifacts/` are not included in the ZIP. The commands above create them.
They have to be loaded with the same scikit-learn version they were saved with.

## Project structure
```
app.py                      Streamlit application
main.py                     command line (analyze, cluster)
config.yaml                 data path and seed
data/                       raw, cleaned and split data
docs/leakage_audit.md       leakage audit
reports/                    project report
src/
  data/                     loading, train/val/test split, EDA
  preprocessing/            cleaning + column lists and preprocessing shared by all tasks
  regression/               Decision Tree, XGBoost, KNN and the final evaluation
  classification/           Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, PCA/LDA comparison
  features/                 PCA analysis and the regression PCA comparison
  clustering/               clustering features, scoring and the main script
  inference/                prediction functions used by the app
outputs/                    results (one folder per section)
artifacts/                  saved models (created by the scripts)
```

## Main results (figures and tables in `outputs/`)
| Section | Figures | Tables |
|---|---|---|
| EDA | `eda/targets.png`, `eda/leakage_check.png` | `eda/variable_overview.csv`, `eda/cleaning_steps.csv`, `eda/skew_outliers.csv` |
| Regression | `regression/test_comparison.png`, `regression/predicted_vs_actual.png` | `regression/*_results.json`, `regression/test_results.json` |
| PCA | `pca/cumulative_variance.png` | `pca/pca_summary.csv`, `pca/regression_pca_comparison.csv` |
| Classification | `classification/baseline_vs_tuned_f1.png`, `classification/test_confusion_matrix.png` | `classification/final_comparison.csv` |
| LDA | `classification/representation_comparison.png`, `classification/lda_scores.png` | `classification/representation_comparison.csv` |
| Clustering | `clustering/pca_2d_clusters.png`, `clustering/agglomerative_dendrogram.png` | `clustering/comparison.csv`, `clustering/cluster_profiles.csv` |

Model selection: regression uses the tuned model with the lowest validation RMSE (XGBoost),
classification uses the tuned model with the highest validation F1 (Random Forest).
The test set is only used once, after the choice.
