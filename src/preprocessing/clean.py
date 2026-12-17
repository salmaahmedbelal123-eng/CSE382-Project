"""Clean H2.csv with fixed rules.

Run from the project root:
    python -m src.preprocessing.clean

Input:  data/raw/H2.csv
Output: data/interim/cleaned.csv  (53,040 rows)

All the rules are fixed (nothing is learned from the data), so it is safe to
clean before the train/val/test split.
"""
from src.data.loader import PROJECT_ROOT, load_h2

CLEAN_PATH = PROJECT_ROOT / "data" / "interim" / "cleaned.csv"

ADR_MAX = 1000    # one booking has ADR = 5400, the next highest is 510, so it is a typing error
BABIES_MAX = 2    # values jump from 2 to 9 and 10


def clean(df):
    """Returns the cleaned data and a list of (step, rows left)."""
    df = df.copy()
    steps = [("Original H2.csv", len(df))]

    # some text values have extra spaces ("   9", "  NULL"), remove them first
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].str.strip()

    # there is no booking ID, so duplicate rows could end up in both train and test
    df = df.drop_duplicates().reset_index(drop=True)
    steps.append(("Remove duplicates", len(df)))

    # Company is about 95% NULL, so we only keep whether there is a company or not
    df["has_company"] = (df["Company"] != "NULL").astype(int)
    df = df.drop(columns=["Company"])

    # bookings with no guests are not real stays
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    df = df[guests > 0].reset_index(drop=True)
    steps.append(("Remove 0-guest bookings", len(df)))

    # 0-night bookings all have ADR = 0 (no price per night can be computed)
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df = df[nights > 0].reset_index(drop=True)
    steps.append(("Remove 0-night bookings", len(df)))

    # ADR = 0 is kept (complementary / group bookings are real)
    df = df[df["ADR"] <= ADR_MAX].reset_index(drop=True)
    steps.append(("Remove ADR > 1,000", len(df)))

    df = df[df["Babies"] <= BABIES_MAX].reset_index(drop=True)
    steps.append(("Remove Babies > 2", len(df)))

    return df, steps


def main():
    df, steps = clean(load_h2())
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    for step, rows in steps:
        print(f"{step:28s} {rows:>7,d}")
    print("Saved", CLEAN_PATH)


if __name__ == "__main__":
    main()
