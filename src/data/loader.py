# Reads the raw H2.csv file (path is in config.yaml)
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config():
    with open(PROJECT_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def load_h2():
    path = PROJECT_ROOT / load_config()["data"]["raw_path"]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Download H2.csv first (link in config.yaml).")
    return pd.read_csv(path)
