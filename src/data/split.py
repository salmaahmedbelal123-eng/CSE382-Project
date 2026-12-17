"""Split the cleaned data into train / validation / test (70 / 15 / 15).

Run from the project root:
    python -m src.data.split

Input:  data/interim/cleaned.csv   (made by python -m src.preprocessing.clean)
Output: data/processed/train.csv, val.csv, test.csv
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.loader import PROJECT_ROOT

SEED = 42
TARGET = "IsCanceled"
TEST_SIZE = 0.15
VAL_SIZE = 0.15

CLEAN_PATH = PROJECT_ROOT / "data" / "interim" / "cleaned.csv"
OUT_DIR = PROJECT_ROOT / "data" / "processed"


def make_splits(df):
    # stratify keeps the same cancel rate (about 30%) in all three parts
    # first take out the test set, we don't touch it until the final evaluation
    train_val, test = train_test_split(df, test_size=TEST_SIZE, random_state=SEED,
                                       stratify=df[TARGET])
    # 15% of the full data is 15/85 of what is left
    train, val = train_test_split(train_val, test_size=VAL_SIZE / (1 - TEST_SIZE),
                                  random_state=SEED, stratify=train_val[TARGET])
    return train, val, test


def main():
    df = pd.read_csv(CLEAN_PATH)
    train, val, test = make_splits(df)
    assert len(train) + len(val) + len(test) == len(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"{name:5s} rows={len(part):6d}  cancel rate={part[TARGET].mean():.4f}")


if __name__ == "__main__":
    main()
