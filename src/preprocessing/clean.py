"""Rule-based cleaning of H2.csv (same rules as notebooks/01_eda_and_cleaning.ipynb, sections 3-7).

Run from the project root:
    python -m src.preprocessing.clean

Input : data/raw/H2.csv
Output: data/interim/cleaned.csv  (53,040 rows)

Every rule is a fixed domain rule, nothing is learned from the data, so cleaning can run
before the train/validation/test split without leaking information.
"""
import pandas as pd

from src.data.loader import PROJECT_ROOT, load_h2

CLEAN_PATH = PROJECT_ROOT / "data" / "interim" / "cleaned.csv"

ADR_MAX = 1000    # one booking has ADR = 5,400, more than 10x the next value (510): entry error
BABIES_MAX = 2    # values jump from 2 to 9 and 10: not plausible


def clean(df: pd.DataFrame):
    """Return (cleaned DataFrame, list of (step, rows left), dict of checked values)."""
    df = df.copy()
    log = [("Original H2.csv", len(df))]
    checks = {}

    # 1) Strip padding spaces ("   9" -> "9", "       NULL" -> "NULL") so duplicates are found.
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    df[text_cols] = df[text_cols].apply(lambda s: s.str.strip())

    # 2) Exact duplicate rows: no booking ID exists, so copies would land in train AND test.
    checks["Exact duplicate rows"] = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append(("Remove duplicates", len(df)))

    # 3) Company is 95% "NULL" -> keep only whether a company is involved.
    df["has_company"] = (df["Company"] != "NULL").astype(int)
    df = df.drop(columns=["Company"])

    # 4) Bookings with nobody staying are not real stays.
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    checks["No guests (0 adults, children, babies)"] = int((guests == 0).sum())
    df = df[guests > 0].reset_index(drop=True)
    log.append(("Remove 0-guest bookings", len(df)))

    # 5) Zero-night bookings all have ADR = 0: the price cannot be computed for 0 nights.
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    checks["Zero nights (all ADR = 0)"] = int((nights == 0).sum())
    df = df[nights > 0].reset_index(drop=True)
    log.append(("Remove 0-night bookings", len(df)))

    # 6) ADR entry error. ADR = 0 (Complementary / Groups) is genuine and kept.
    checks["ADR = 0 (kept: complementary/groups)"] = int((df["ADR"] == 0).sum())
    checks["ADR > 1,000 (entry error 5,400)"] = int((df["ADR"] > ADR_MAX).sum())
    df = df[df["ADR"] <= ADR_MAX].reset_index(drop=True)
    log.append(("Remove ADR > 1,000", len(df)))

    # 7) Implausible number of babies.
    checks["Babies > 2 (values 9 and 10)"] = int((df["Babies"] > BABIES_MAX).sum())
    df = df[df["Babies"] <= BABIES_MAX].reset_index(drop=True)
    log.append(("Remove Babies > 2", len(df)))

    checks["0 adults, children only (kept)"] = int((df["Adults"] == 0).sum())
    checks["Negative ADR"] = int((df["ADR"] < 0).sum())
    return df, log, checks


def main() -> None:
    df, log, _ = clean(load_h2())
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    for step, rows in log:
        print(f"{step:28s} {rows:>7,d}")
    print(f"Saved {CLEAN_PATH}")


if __name__ == "__main__":
    main()
