"""Figures and tables for the report section "Data understanding and preprocessing".

Run from the project root:
    python -m src.eda.make_preprocessing_figures

Cleaning comes from src/preprocessing/clean.py and the split from src/data/split.py, so the
figures use exactly the same data as the models.

Inputs : data/raw/H2.csv
Outputs: outputs/figures/eda_{types_cardinality,cleaning_funnel,skew_outliers}.png, outputs/tables/eda_*.csv
Rules  : plots about the targets use the TRAIN split only; val/test are only counted.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from src.data.split import make_splits
from src.preprocessing.clean import clean

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "H2.csv"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
SEED = 42
BLUE, RED, GREY, ORANGE = "steelblue", "indianred", "#9a9a9a", "#d08c2f"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
sns.set_style("whitegrid")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("saved", name)


# ----------------------------------------------------------------------------------------
# 1. Load and inspect the raw data
# ----------------------------------------------------------------------------------------
raw = pd.read_csv(RAW)
text_cols = raw.select_dtypes(include=["object", "string"]).columns
raw[text_cols] = raw[text_cols].apply(lambda s: s.str.strip())
print("raw shape", raw.shape)

# Variable types + cardinality + ranges (one table)
info = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "n_unique": raw.nunique(),
    "missing_NaN": raw.isna().sum(),
    "missing_NULL_text": (raw.astype(str) == "NULL").sum(),
})
num = raw.select_dtypes(include="number")
info["min"] = num.min()
info["max"] = num.max()
info.to_csv(TAB / "eda_variable_overview.csv")
num.describe().T.round(2).to_csv(TAB / "eda_summary_statistics_raw.csv")

# Figure: variable types and category cardinality
cat_cols = ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
            "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "Company",
            "CustomerType", "ReservationStatus", "ReservationStatusDate"]
card = raw[cat_cols].nunique().sort_values()
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1, 2.2]})
# * Children is float only because of its 4 missing values
types = pd.Series({
    "Numeric count / integer": int((raw.dtypes == "int64").sum()) - 2,
    "Binary flag (IsCanceled, IsRepeatedGuest)": 2,
    "Float (ADR, Children)": int((raw.dtypes == "float64").sum()),
    "Text category": int(len(text_cols)) - 2,
    "Text ID (Agent, Company)": 2,
})
axes[0].barh(types.index, types.values, color=BLUE)
for i, v in enumerate(types.values):
    axes[0].text(v, i, f" {v}", va="center")
axes[0].set_title(f"Variable types (31 source columns)")
axes[0].set_xlim(0, types.max() * 1.25)
colors = [RED if v > 50 else BLUE for v in card.values]
axes[1].barh(card.index, card.values, color=colors)
axes[1].set_xscale("log")
for i, v in enumerate(card.values):
    axes[1].text(v, i, f" {v:,}", va="center", fontsize=9)
axes[1].set_title("Category cardinality (number of distinct values, log scale)\nred = high cardinality (>50)")
axes[1].set_xlim(1, card.max() * 3)
save(fig, "eda_types_cardinality.png")

# ----------------------------------------------------------------------------------------
# 2. Cleaning (same rules and order as the notebook)
# ----------------------------------------------------------------------------------------
df, log, checks = clean(raw)   # same rules as src/preprocessing/clean.py

pd.DataFrame(log, columns=["step", "rows_left"]).to_csv(TAB / "eda_cleaning_log.csv", index=False)
pd.Series(checks, name="rows").to_csv(TAB / "eda_invalid_value_checks.csv")
assert len(df) == 53040, len(df)

# Figure: cleaning funnel + invalid value checks
fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))
steps, rows = zip(*log)
axes[0].barh(steps[::-1], rows[::-1], color=[BLUE] * (len(rows) - 1) + [GREY])
for i, r in enumerate(rows[::-1]):
    axes[0].text(r, i, f" {r:,}", va="center")
axes[0].set_xlim(0, 95000)
axes[0].set_title("Rows left after each cleaning step")
ch = pd.Series(checks)
kept = ch.index.str.contains("kept") | ch.index.str.startswith("Negative")
axes[1].barh(ch.index[::-1], ch.values[::-1], color=np.where(kept[::-1], GREY, RED))
axes[1].set_xscale("symlog")
for i, v in enumerate(ch.values[::-1]):
    axes[1].text(max(v, 0.1), i, f" {v:,}", va="center")
axes[1].set_xlim(0, ch.max() * 4)
axes[1].set_title("Invalid / unusual values found\nred = rows removed, grey = checked and kept")
save(fig, "eda_cleaning_funnel.png")

# ----------------------------------------------------------------------------------------
# 3. Split (identical to src/data/split.py) and train-only analysis
# ----------------------------------------------------------------------------------------
train, val, test = make_splits(df)   # identical to src/data/split.py
print("split", len(train), len(val), len(test))

# Summary statistics of the cleaned TRAIN set
train.describe().T.round(2).to_csv(TAB / "eda_summary_statistics_train.csv")

# Skewness and outliers (IQR rule) on TRAIN
cont = ["LeadTime", "ADR", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
        "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "BookingChanges",
        "DaysInWaitingList", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
rows = []
for c in cont:
    s = train[c]
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = ((s < lo) | (s > hi)).mean() * 100
    rows.append({"feature": c, "skew": round(s.skew(), 2),
                 "skew_log1p": round(np.log1p(s).skew(), 2),
                 "pct_zero": round((s == 0).mean() * 100, 1),
                 "iqr_upper_fence": round(hi, 1), "pct_outliers_iqr": round(out, 2),
                 "max": s.max()})
sk = pd.DataFrame(rows).set_index("feature").sort_values("skew")
sk.to_csv(TAB / "eda_skew_outliers_train.csv")

fig, axes = plt.subplots(1, 2, figsize=(17, 6))
y = np.arange(len(sk))
axes[0].barh(y - 0.2, sk["skew"], height=0.4, color=RED, label="raw")
axes[0].barh(y + 0.2, sk["skew_log1p"], height=0.4, color=BLUE, label="log1p")
axes[0].set_yticks(y, sk.index)
axes[0].axvline(1, color="black", ls="--", lw=0.8)
axes[0].axvline(-1, color="black", ls="--", lw=0.8)
axes[0].set_xscale("symlog")
axes[0].legend()
axes[0].set_title("Skewness (train) before and after log1p\n|skew| > 1 = strongly skewed")
axes[1].barh(sk.index, sk["pct_outliers_iqr"], color=ORANGE)
for i, (v, z) in enumerate(zip(sk["pct_outliers_iqr"], sk["pct_zero"])):
    axes[1].text(v, i, f" {v:.1f}%  (zeros {z:.0f}%)", va="center", fontsize=9)
axes[1].set_xlim(0, sk["pct_outliers_iqr"].max() * 1.6)
axes[1].set_title("Share of IQR outliers (1.5 x IQR) per feature (train)")
save(fig, "eda_skew_outliers.png")

# Numbers used in the report
print(sk)
print("Country NaN after dedup:", df["Country"].isna().sum())
print("raw country NaN canceled:", raw.loc[raw["Country"].isna(), "IsCanceled"].mean())
print("train year share:", train["ArrivalDateYear"].value_counts(normalize=True).round(3).to_dict())
print("test year share:", test["ArrivalDateYear"].value_counts(normalize=True).round(3).to_dict())
print("ADR describe raw:", raw["ADR"].describe().round(2).to_dict())
print(info)
