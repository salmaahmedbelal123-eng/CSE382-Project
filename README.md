# City Hotel Booking Demand — Regression, Classification & Clustering
CSE382 – Introduction to Machine Learning | End-to-End ML Project (Dataset: H2.csv, City Hotel)

, section 15. Reports are in `reports/`, design decisions in `docs/`.

## Reproducibility
Fixed seed = 42 (see `config.yaml`). Trained artifacts are NOT in git; regenerate with the train/tune commands.

## Data preparation (run from the project root)
```bash
python -m src.preprocessing.clean              # data/raw/H2.csv -> data/interim/cleaned.csv (53,040 rows)
python -m src.data.split                       # -> data/processed/train.csv, val.csv, test.csv (70/15/15, seed 42)
python main.py analyze                         # dataset information, cleaning and split summary
python main.py analyze --figures               # same, and regenerate the EDA figures in outputs/figures
```

## Training, evaluation and the application (run from the project root)
```bash
# Classification (IsCanceled)
python -m src.classification.train                    # untuned baselines (train vs validation)
python -m src.classification.tune_lr_rf               # tune Logistic Regression (GridSearchCV) + Random Forest (Optuna)
python -m src.classification.tune_dt_hgb              # tune Decision Tree (RandomizedSearchCV) + HistGradientBoosting (Optuna)
python -m src.classification.finalize                 # choose by validation F1, test once, save artifacts/classification_model.joblib
python -m src.classification.compare_representations  # original vs PCA vs LDA features

# Regression (ADR)
python src/regression/decision_tree.py
python src/regression/xgboost_model.py
python src/regression/knn_regressor.py
python src/evaluation/evaluate_regression.py          # choose by validation RMSE, test once

# PCA (both tasks)
python src/features/run_pca_analysis.py
python src/features/run_pca_comparison.py

# Application (loads the saved pipelines from artifacts/)
streamlit run app.py
```
Saved models in `artifacts/` are not in git (see `.gitignore`); run the commands above to create them.
They must be loaded with the same scikit-learn version they were saved with.
