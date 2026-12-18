# Leakage Audit

## Prediction points
- **Classification (IsCanceled):** the moment the booking is made (before check-in, cancellation or any later change).
  A column can only be an input if its value is already known at that moment.
- **Regression (ADR):** the same point, the moment the booking is made.
- **Clustering:** also booking time. The clusters are built only from what is known when the booking is made.
  No outcome is used to build the clusters or to choose their settings. `IsCanceled` and a few other columns
  are only used afterwards, to describe the clusters (see `DROP_REASONS` in `src/clustering/features.py`).

## Features dropped and why

Evidence: `outputs/eda/leakage_check.png` (cancel rate by parking spaces and by room change, train set).

| Feature | Regression | Classification | Clustering | Reason |
|---------|-----------|----------------|-----------|--------|
| IsCanceled | drop | target | not used, describes clusters afterwards | the final outcome of the booking |
| ReservationStatus | drop | drop | drop | the outcome written in words (Canceled / No-Show = 100% canceled, Check-Out = 0%) |
| ReservationStatusDate | drop | drop | drop | the date the final status was set |
| AssignedRoomType | drop | drop | drop | decided at check-in; canceled bookings never reach check-in |
| RequiredCarParkingSpaces | drop | drop | not an input, describes clusters afterwards | recorded for guests who arrive (0% canceled with parking) |
| TotalOfSpecialRequests | drop | drop | not an input, describes clusters afterwards | stored as the final count, which grows until arrival |
| BookingChanges | drop | drop | drop | counts changes until check-in or cancellation |
| DaysInWaitingList | drop | drop | drop | days waited before confirmation, not known yet when the booking is made |
| Country | kept | kept, flagged | not used (flagged, about 170 values) | 22 of 24 rows with no country were canceled (92%), so it may be completed at check-in |

**Kept for classification (known at booking time):** LeadTime, ArrivalDateYear / Month / WeekNumber / DayOfMonth,
StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, Meal, Country, MarketSegment,
DistributionChannel, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled,
ReservedRoomType, DepositType, Agent, CustomerType, ADR, has_company.
Regression uses the same list without ADR (it is the target).

**Borderline, kept on purpose:**
- ADR (as an input for classification): stored as the final average daily rate, but it comes from the rate plan chosen at booking.
- DepositType: known at booking. "Non Refund" is strongly linked to cancellation in this data. That is a real pattern, not leakage.

Both supervised tasks use the same timing rule. The drop lists are in `src/preprocessing/feature_matrix.py`
(`REGRESSION_DROP_COLS`, `CLASSIFICATION_DROP_COLS`) and every script imports them from there.

## Separation of steps
- **Cleaning** (`src/preprocessing/clean.py`) runs before the split. It only uses fixed rules (duplicates,
  0 guests, 0 nights, ADR > 1,000, Babies > 2) and learns nothing from the data.
- **Duplicates** are removed before the split, so copies of one booking cannot be in both train and test.
- **Split** (`src/data/split.py`): stratified 70/15/15, seed 42. The test set is only used in the final evaluation.
- **Preprocessing**: filling missing values, scaling and one-hot encoding are all inside one scikit-learn Pipeline,
  fitted on the training rows only and then applied unchanged to validation, test and new bookings.
- **EDA** about the targets uses the training split only.
- **Tuning**: cross-validation inside the training set only (5-fold for regression, 3-fold stratified for
  classification). The validation set is used to choose the final model, the test set is opened once at the end.
- **PCA / LDA**: both are steps inside the Pipeline (preprocessing -> PCA or LDA -> model), so they are only fitted
  on training data. The number of PCA components is chosen on the training set.
- **Clustering** (`src/clustering/`): unsupervised, so all 53,040 cleaned bookings are used (no target, no split).
  Inputs: LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, ADR, Meal, DistributionChannel, ReservedRoomType,
  HasChildren, IsRepeatedGuest, has_company. An `assert` checks that none of them is in `OUTCOME_COLS` or
  `NOT_KNOWN_AT_BOOKING`. Settings are chosen with Silhouette (tie-break Davies-Bouldin) among valid results only.
  `IsCanceled`, `MarketSegment`, `DepositType`, `TotalOfSpecialRequests` and `RequiredCarParkingSpaces` are only
  used to describe the clusters.
