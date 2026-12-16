"""Data loading, cleaning, feature engineering and sklearn pipeline construction.

Dataset: "Bengaluru House Price Data" (Kaggle, amitabhajoy).
Columns: area_type, availability, location, size, society, total_sqft, bath,
balcony, price (price is in Lakhs of Indian Rupees; 1 Lakh = 100,000 INR).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "dataset" / "Bengaluru_House_Data.csv"

# A third-party GitHub mirror of the Kaggle file. Used only by `--download`.
# The authoritative source is the Kaggle page listed in README.md.
DATASET_MIRROR_URL = (
    "https://raw.githubusercontent.com/aditya-1967/ML/main/Bengaluru_House_Data.csv"
)

REQUIRED_COLUMNS = [
    "area_type", "availability", "location", "size", "total_sqft", "bath", "balcony", "price",
]

CITY = "Bengaluru"  # The dataset covers a single city.
LAKH = 100_000

NUMERIC_FEATURES = ["log_sqft", "bhk", "bath", "balcony", "log_sqft_per_bhk", "bath_per_bhk", "extra_baths"]
CATEGORICAL_FEATURES = ["area_type", "possession"]
LOCATION_FEATURE = "location"
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [LOCATION_FEATURE]
TARGET = "price"  # in Lakhs

MIN_LOCATION_FREQUENCY = 10  # rarer locations are pooled into an "infrequent" bucket by the encoder
MIN_SQFT_PER_BHK = 300       # structural rule: a bedroom smaller than this is a data error
MAX_BHK = 10
MAX_SQFT = 30_000            # larger "areas" are land parcels / unit-conversion artefacts, not houses

# Conversion of non-square-foot units found in the `total_sqft` column.
SQFT_UNITS = {
    "sq. meter": 10.7639,
    "sq. yards": 9.0,
    "acres": 43560.0,
    "guntha": 1089.0,
    "perch": 272.25,
    "cents": 435.6,
    "grounds": 2400.0,
}

POSSESSION_READY = "Ready to Move"
POSSESSION_UC = "Under Construction"


class DatasetError(RuntimeError):
    """Raised when the dataset is missing or malformed."""


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw_data(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Read the raw CSV, raising a descriptive DatasetError on any problem."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(
            f"Dataset not found at '{path}'. Download Bengaluru_House_Data.csv "
            "(see dataset/README.md) and place it in the dataset/ folder, or run "
            "`python train_model.py --download`."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - corrupted file
        raise DatasetError(f"Could not read '{path.name}': {exc}") from exc
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError(f"Dataset is missing required columns: {missing}")
    if len(df) < 500:
        raise DatasetError("Dataset has fewer than 500 rows; it looks truncated.")
    return df


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def parse_sqft(value) -> float:
    """Convert strings such as '1200', '2100 - 2850' or '34.46Sq. Meter' to square feet."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    try:
        return float(text)
    except ValueError:
        pass
    range_match = re.fullmatch(r"([\d.]+)\s*-\s*([\d.]+)", text)
    if range_match:
        return (float(range_match.group(1)) + float(range_match.group(2))) / 2.0
    unit_match = re.fullmatch(r"([\d.]+)\s*([a-z. ]+)", text)
    if unit_match:
        unit = unit_match.group(2).strip()
        if unit in SQFT_UNITS:
            return float(unit_match.group(1)) * SQFT_UNITS[unit]
    return np.nan


def parse_bhk(value) -> float:
    """Extract the leading integer from '2 BHK' / '4 Bedroom' / '1 RK'."""
    if pd.isna(value):
        return np.nan
    match = re.match(r"\s*(\d+)", str(value))
    return float(match.group(1)) if match else np.nan


def _normalise_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def clean_dataset(raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the raw dataset using rules that do NOT look at the target price.

    Returns the cleaned frame and a report (step, rows_removed, rows_remaining).
    Price-based outlier trimming is deliberately kept out of here and applied to
    the training split only (see `trim_price_outliers`), so test metrics are not
    flattered by removing hard-to-predict rows.
    """
    steps = []
    df = raw.copy()
    steps.append(("Raw rows", 0, len(df)))

    before = len(df)
    df = df.drop_duplicates()
    steps.append(("Remove duplicate rows", before - len(df), len(df)))

    before = len(df)
    df = df.dropna(subset=["location", "size", "bath", "total_sqft", "price"])
    steps.append(("Remove rows missing location, size, bath, area or price", before - len(df), len(df)))

    df["location"] = _normalise_text(df["location"])
    df["area_type"] = _normalise_text(df["area_type"])
    df["bhk"] = df["size"].map(parse_bhk)
    df["total_sqft"] = df["total_sqft"].map(parse_sqft)

    before = len(df)
    df = df.dropna(subset=["bhk", "total_sqft"])
    steps.append(("Remove rows with unparseable area or BHK", before - len(df), len(df)))

    before = len(df)
    df = df[(df["bhk"] >= 1) & (df["bhk"] <= MAX_BHK) & (df["total_sqft"] > 0) & (df["price"] > 0)]
    steps.append((f"Remove BHK outside 1-{MAX_BHK} or non-positive area/price", before - len(df), len(df)))

    before = len(df)
    df = df[df["total_sqft"] <= MAX_SQFT]
    steps.append((f"Remove areas above {MAX_SQFT:,} sq ft (land parcels / unit artefacts)", before - len(df), len(df)))

    before = len(df)
    df = df[df["total_sqft"] / df["bhk"] >= MIN_SQFT_PER_BHK]
    steps.append((f"Remove rows under {MIN_SQFT_PER_BHK} sq ft per bedroom", before - len(df), len(df)))

    before = len(df)
    df = df[df["bath"] <= df["bhk"] + 2]
    steps.append(("Remove rows with more than BHK + 2 bathrooms", before - len(df), len(df)))

    df["possession"] = np.where(
        df["availability"].astype(str).str.strip().str.lower() == "ready to move",
        POSSESSION_READY,
        POSSESSION_UC,
    )
    df["price_per_sqft"] = df["price"] * LAKH / df["total_sqft"]
    df["bath"] = df["bath"].astype(float)
    df = df.drop_duplicates().reset_index(drop=True)

    report = pd.DataFrame(steps, columns=["Step", "Rows removed", "Rows remaining"])
    return df, report


def trim_price_outliers(train: pd.DataFrame) -> pd.DataFrame:
    """Drop training rows whose price per sq ft is extreme (training split only).

    Uses a per-location 1.5xIQR fence where the location has >= 10 rows and a
    global 0.5%-99.5% band otherwise.
    """
    lo, hi = train["price_per_sqft"].quantile([0.005, 0.995])
    keep = train["price_per_sqft"].between(lo, hi)
    counts = train["location"].map(train["location"].value_counts())
    grouped = train.groupby("location")["price_per_sqft"]
    q1 = grouped.transform(lambda s: s.quantile(0.25))
    q3 = grouped.transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    in_fence = train["price_per_sqft"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    keep &= in_fence | (counts < 10)
    return train[keep]


# --------------------------------------------------------------------------- #
# Feature engineering and pipeline
# --------------------------------------------------------------------------- #
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features. Requires total_sqft, bhk, bath, balcony, area_type, possession, location."""
    out = df.copy()
    out["log_sqft"] = np.log1p(out["total_sqft"].astype(float))
    sqft_per_bhk = out["total_sqft"].astype(float) / out["bhk"].astype(float)
    out["log_sqft_per_bhk"] = np.log1p(sqft_per_bhk)
    out["bath_per_bhk"] = out["bath"].astype(float) / out["bhk"].astype(float)
    out["extra_baths"] = out["bath"].astype(float) - out["bhk"].astype(float)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Imputation + scaling for numbers, one-hot encoding for categories.

    Locations seen fewer than MIN_LOCATION_FREQUENCY times in training, and
    locations never seen at all, fall into one shared 'infrequent' column
    instead of raising an error.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore")
    location = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=MIN_LOCATION_FREQUENCY,
    )
    # Cross-fitted target encoding gives tree models a dense "how expensive is this
    # location" signal; unseen locations fall back to the global mean.
    location_level = TargetEncoder(target_type="continuous", smooth="auto", cv=5)
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
        ("loc", location, [LOCATION_FEATURE]),
        ("locenc", location_level, [LOCATION_FEATURE]),
    ])


def dataset_summary(df: pd.DataFrame) -> dict:
    """Headline statistics computed from the cleaned dataset (used on the home page)."""
    loc_counts = df["location"].value_counts()
    return {
        "listings": int(len(df)),
        "locations": int(df["location"].nunique()),
        "median_price_lakh": float(df["price"].median()),
        "mean_price_lakh": float(df["price"].mean()),
        "median_price_per_sqft": float(df["price_per_sqft"].median()),
        "median_sqft": float(df["total_sqft"].median()),
        "frequent_locations": int((loc_counts >= MIN_LOCATION_FREQUENCY).sum()),
    }
