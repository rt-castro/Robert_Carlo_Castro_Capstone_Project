"""Data loading and preprocessing helpers for the eCommerce recommender capstone."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

DATA_FILE = "kz.csv"


def ensure_directories() -> None:
    """Create project directories required by the pipeline."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_raw_data_path(filename: str = DATA_FILE) -> Path:
    """Return the expected raw dataset path."""
    return RAW_DATA_DIR / filename


def load_raw_data(filename: str = DATA_FILE, nrows: int | None = None) -> pd.DataFrame:
    """Load the Kaggle eCommerce dataset."""
    csv_path = get_raw_data_path(filename)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Download the Kaggle file and place it in data/raw/."
        )

    return pd.read_csv(csv_path, nrows=nrows)


def summarize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Create a compact dataset summary table."""
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null_count": df.notna().sum(),
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(dropna=True),
        }
    )
    return summary.sort_index()


def clean_ecommerce_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw eCommerce events table."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()

    if "event_time" in cleaned.columns:
        cleaned["event_time"] = pd.to_datetime(cleaned["event_time"], errors="coerce")

    if "brand" in cleaned.columns:
        cleaned["brand"] = cleaned["brand"].fillna("unknown")

    if "category_code" in cleaned.columns:
        cleaned["category_code"] = cleaned["category_code"].fillna("unknown.unknown")
        category_levels = cleaned["category_code"].str.split(".", expand=True, n=2)
        cleaned["category_level_1"] = category_levels.iloc[:, 0].fillna("unknown")
        cleaned["category_level_2"] = category_levels.iloc[:, 1].fillna("unknown")
        if category_levels.shape[1] > 2:
            cleaned["category_level_3"] = category_levels.iloc[:, 2].fillna("unknown")
        else:
            cleaned["category_level_3"] = "unknown"

    if "price" in cleaned.columns:
        cleaned["price"] = pd.to_numeric(cleaned["price"], errors="coerce")
        cleaned["price"] = cleaned["price"].fillna(cleaned["price"].median())

    if "user_id" in cleaned.columns:
        cleaned = cleaned.dropna(subset=["user_id"])
        cleaned["user_id"] = cleaned["user_id"].astype("int64")

    if "product_id" in cleaned.columns:
        cleaned["product_id"] = cleaned["product_id"].astype("int64")

    return cleaned


def build_interaction_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate event-level data to user-product interactions."""
    required_columns = {"user_id", "product_id", "price"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    aggregation = (
        df.groupby(["user_id", "product_id"], as_index=False)
        .agg(
            quantity=("product_id", "size"),
            price=("price", "median"),
            first_event_time=("event_time", "min"),
            last_event_time=("event_time", "max"),
        )
        .sort_values(["user_id", "quantity", "product_id"], ascending=[True, False, True])
    )
    aggregation["revenue"] = aggregation["quantity"] * aggregation["price"]
    return aggregation


def save_processed_data(df: pd.DataFrame, filename: str) -> Path:
    """Save processed data under data/processed."""
    ensure_directories()
    output_path = PROCESSED_DATA_DIR / filename
    df.to_csv(output_path, index=False)
    return output_path
