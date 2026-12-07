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
