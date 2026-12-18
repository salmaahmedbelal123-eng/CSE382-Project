"""Dataset information and EDA for `python main.py analyze`.

    python main.py analyze             print the dataset summary
    python main.py analyze --figures   also save the EDA figures and tables in outputs/eda/

Plots and statistics about the data use the TRAIN split only.
"""
import matplotlib
matplotlib.use("Agg")   # save the figures to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd

from src.data.loader import PROJECT_ROOT, load_h2
from src.data.split import make_splits
from src.preprocessing.clean import clean

OUT_DIR = PROJECT_ROOT / "outputs" / "eda"

# number columns we checked for skew and outliers
SKEW_COLS = ["LeadTime", "ADR", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
             "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "BookingChanges",
             "DaysInWaitingList", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"]


# six of these columns are also plotted
PLOT_COLS = ["LeadTime", "ADR", "StaysInWeekNights", "PreviousCancellations", "BookingChanges",
             "DaysInWaitingList"]


def variable_overview(raw):
    """Type, number of different values, missing values and range of every column."""
    raw = raw.copy()
    for col in raw.select_dtypes(include="object").columns:
        raw[col] = raw[col].str.strip()
    table = pd.DataFrame({
        "type": raw.dtypes.astype(str),
        "unique_values": raw.nunique(),
        "missing": raw.isna().sum() + (raw == "NULL").sum(),   # Agent and Company use the text "NULL"
    })
    numbers = raw.select_dtypes(include="number")
    table["min"] = numbers.min()
    table["max"] = numbers.max()
    return table


def skew_and_outliers(train):
    """Skewness and share of outliers (1.5 x IQR rule) of the number columns."""
    rows = []
    for col in SKEW_COLS:
        values = train[col]
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        outliers = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
        rows.append({"column": col, "skew": round(values.skew(), 2),
                     "percent_zero": round((values == 0).mean() * 100, 1),
                     "percent_outliers": round(outliers.mean() * 100, 2), "max": values.max()})
    return pd.DataFrame(rows)


def plot_targets(train):
    """The two targets: ADR distribution and how many bookings are canceled."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].hist(train["ADR"], bins=60, color="steelblue")
    axes[0].set_title("ADR distribution (train)")
    axes[0].set_xlabel("ADR (EUR per night)")
    axes[0].set_ylabel("Bookings")

    counts = train["IsCanceled"].value_counts().sort_index()
    axes[1].bar(["Not canceled (0)", "Canceled (1)"], counts.values, color=["steelblue", "indianred"])
    for i, n in enumerate(counts.values):
        axes[1].text(i, n, f"{n:,} ({n / counts.sum():.0%})", ha="center", va="bottom")
    axes[1].set_ylim(0, counts.max() * 1.15)
    axes[1].set_title("IsCanceled (train)")
    axes[1].set_ylabel("Bookings")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "targets.png", dpi=150)
    plt.close(fig)


def plot_skewed_columns(train):
    """Box plot of each column in PLOT_COLS. Points outside the whiskers are outliers (1.5 x IQR)."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for ax, col in zip(axes.flatten(), PLOT_COLS):
        ax.boxplot(train[col], vert=False, whis=1.5)
        ax.set_title(f"{col} (skew = {train[col].skew():.2f})")
        ax.set_yticks([])
    fig.suptitle("Skewed number columns and outliers (train)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "skew_outliers.png", dpi=150)
    plt.close(fig)


def plot_leakage_check(train):
    """Two columns that look harmless but are only filled in for guests who actually arrive."""
    parking = train["RequiredCarParkingSpaces"].gt(0).map({False: "0 spaces", True: "1 or more"})
    room = (train["AssignedRoomType"] != train["ReservedRoomType"]).map({False: "same room",
                                                                          True: "different room"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, groups, title in [(axes[0], parking, "RequiredCarParkingSpaces"),
                              (axes[1], room, "AssignedRoomType vs ReservedRoomType")]:
        rate = train.groupby(groups)["IsCanceled"].mean() * 100
        ax.bar(rate.index, rate.values, color="indianred")
        for i, r in enumerate(rate.values):
            ax.text(i, r, f"{r:.0f}%", ha="center", va="bottom")
        ax.set_title(title)
        ax.set_ylabel("Canceled (%)")
        ax.set_ylim(0, 100)
    fig.suptitle("Cancel rate by group (train): these columns are filled in after the booking")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "leakage_check.png", dpi=150)
    plt.close(fig)


def run(make_figures=False):
    raw = load_h2()
    print(f"Rows: {len(raw):,}   Columns: {raw.shape[1]}")
    print(f"Arrival years: {raw['ArrivalDateYear'].min()}-{raw['ArrivalDateYear'].max()}")

    overview = variable_overview(raw)
    print("\nMissing values in the raw data:")
    print(overview.loc[overview["missing"] > 0, "missing"].to_string())

    df, steps = clean(raw)
    print("\nCleaning steps:")
    for step, rows in steps:
        print(f"  {step:28s} {rows:>7,d}")

    train, val, test = make_splits(df)
    print("\nSplit (stratified on IsCanceled, seed 42):")
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        print(f"  {name:10s} rows={len(part):>6,d}  cancel rate={part['IsCanceled'].mean():.3f}")

    print(f"\nADR (train): mean {train['ADR'].mean():.1f}, median {train['ADR'].median():.1f}, "
          f"skew {train['ADR'].skew():.2f}")
    print(f"IsCanceled (train): {train['IsCanceled'].mean() * 100:.1f}% canceled")

    if make_figures:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        overview.to_csv(OUT_DIR / "variable_overview.csv")
        pd.DataFrame(steps, columns=["step", "rows_left"]).to_csv(OUT_DIR / "cleaning_steps.csv", index=False)
        skew_and_outliers(train).to_csv(OUT_DIR / "skew_outliers.csv", index=False)
        plot_targets(train)
        plot_skewed_columns(train)
        plot_leakage_check(train)
        print("\nSaved the EDA figures and tables in", OUT_DIR)
