"""Dataset information and analysis results for `python main.py analyze`."""
import runpy

import pandas as pd

from src.data.loader import PROJECT_ROOT, load_h2
from src.data.split import make_splits
from src.preprocessing.clean import clean

FIGURES = PROJECT_ROOT / "outputs" / "figures"


def section(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def run(make_figures: bool = False) -> None:
    raw = load_h2()

    section("Dataset (H2.csv, City Hotel)")
    print(f"Rows: {len(raw):,}   Columns: {raw.shape[1]}")
    print(f"Arrival years: {raw['ArrivalDateYear'].min()}-{raw['ArrivalDateYear'].max()}")
    kinds = raw.dtypes.map(lambda t: "numeric" if pd.api.types.is_numeric_dtype(t) else "text")
    print(f"Numeric columns: {(kinds == 'numeric').sum()}   Text columns: {(kinds == 'text').sum()}")

    section("Missing values (raw, 'NULL' text counted as missing)")
    stripped = raw.apply(lambda s: s.str.strip() if s.dtype == object else s)
    missing = stripped.isna().sum() + (stripped == "NULL").sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    for col, n in missing.items():
        print(f"{col:12s} {n:>7,d}  ({n / len(raw) * 100:.2f}%)")

    section("Cleaning (src/preprocessing/clean.py)")
    df, log, _ = clean(raw)
    for step, rows in log:
        print(f"{step:28s} {rows:>7,d}")

    section("Train / validation / test split (stratified, seed 42)")
    parts = dict(zip(["train", "validation", "test"], make_splits(df)))
    for name, part in parts.items():
        print(f"{name:10s} rows={len(part):>6,d}  cancel rate={part['IsCanceled'].mean():.3f}")

    train = parts["train"]
    section("Targets (train only)")
    print(f"ADR: mean {train['ADR'].mean():.1f}, median {train['ADR'].median():.1f}, "
          f"min {train['ADR'].min():.0f}, max {train['ADR'].max():.0f}, skew {train['ADR'].skew():.2f}")
    print(f"IsCanceled: {train['IsCanceled'].mean() * 100:.1f}% canceled")

    if make_figures:
        section("Regenerating EDA figures")
        runpy.run_module("src.eda.make_preprocessing_figures", run_name="__main__")

    section("Figures (outputs/figures)")
    for f in sorted(FIGURES.glob("*.png")):
        print(f.name)
