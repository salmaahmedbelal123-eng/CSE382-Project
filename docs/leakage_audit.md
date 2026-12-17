# Leakage Audit

## Prediction points
- **Classification (IsCanceled):** at the moment the booking is created (before check-in, cancellation or any
  later change). Details: `docs/classification_milestone1.md`.
- **Regression (ADR):** at the moment the booking is created, the same point as classification (recorded in the regression results files as `"prediction_point": "booking time"`).
- **Clustering:** _to be decided by the clustering owner._ Rule from the specification: clusters must be found
  from booking attributes only, without an outcome, and their parameters must not be chosen with the target labels.

## Features dropped and why

Evidence: `notebooks/01_eda_and_cleaning.ipynb`, sections 6, 9 and 10, and `outputs/figures/cancel_leakage_check.png`.

| Feature | Regression | Classification | Clustering | Reason |
|---------|-----------|----------------|-----------|--------|
| IsCanceled | drop | target | _to decide_ | the final outcome of the booking, known only after the price is set |
| ReservationStatus | drop | drop | _to decide_ | the outcome written in words (Canceled / No-Show = 100% canceled, Check-Out = 0%) |
| ReservationStatusDate | drop | drop | _to decide_ | the date the final status was set |
| AssignedRoomType | drop | drop | _to decide_ | decided at check-in, after the price; canceled bookings never reach check-in |
| RequiredCarParkingSpaces | drop | drop | _to decide_ | recorded for guests who arrive (0% canceled with parking) |
| TotalOfSpecialRequests | drop | drop | _to decide_ | stored as the final count, which grows until arrival |
| BookingChanges | drop | drop | _to decide_ | counts changes until check-in or cancellation |
| DaysInWaitingList | drop | drop | _to decide_ | days waited before confirmation: not yet known when the booking is made |
| Country | _to decide_ | kept, flagged | _to decide_ | 22 of 24 rows with no country were canceled (92%): it may be completed at check-in |

All other columns are kept for classification (list in `docs/classification_milestone1.md`).
Both supervised tasks use the same timing rule: every column not known when the booking is made is dropped.
The lists live in ONE place, `src/preprocessing/feature_matrix.py` (`REGRESSION_DROP_COLS`, `CLASSIFICATION_DROP_COLS`),
and every script (models, PCA, LDA, app) imports them from there.

## Separation of steps
- **Cleaning** (`src/preprocessing/clean.py`) runs before the split. It uses fixed rules only (duplicates,
  0 guests, 0 nights, ADR > 1,000, Babies > 2) and learns nothing from the data.
- **Duplicates** are removed before the split, so copies of one booking cannot be in both train and test.
- **Split** (`src/data/split.py`): stratified 70/15/15, seed 42. The test set is not used until the final evaluation.
- **Preprocessing** (`src/classification/features.py`): Agent → `NoAgent` category, missing-value filling,
  scaling and one-hot encoding are all inside one scikit-learn Pipeline, fitted on the training rows only and
  then applied unchanged to validation, test and new bookings.
- **Target EDA** uses the training split only.
- **Tuning**: cross-validation inside the training set (Decision Tree `max_depth`: 5-fold CV on train).
- **PCA / LDA**: _to be added by the PCA/LDA owner_ (must be fitted inside the pipeline on training data).
