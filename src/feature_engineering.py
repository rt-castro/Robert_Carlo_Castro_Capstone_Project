"""Feature engineering helpers for the eCommerce recommender capstone."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time-based features from event timestamps."""
    featured = df.copy()
    if "event_time" not in featured.columns:
        return featured

    featured["event_time"] = pd.to_datetime(featured["event_time"], errors="coerce")
    featured["event_date"] = featured["event_time"].dt.date
    featured["event_hour"] = featured["event_time"].dt.hour
    featured["event_dayofweek"] = featured["event_time"].dt.dayofweek
    featured["event_month"] = featured["event_time"].dt.month
    featured["is_weekend"] = featured["event_dayofweek"].isin([5, 6]).astype(int)
    return featured


def build_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create recency-frequency-monetary features at the user level."""
    if "user_id" not in df.columns or "event_time" not in df.columns:
        raise ValueError("Expected user_id and event_time columns for RFM features.")

    working = df.copy()
    working["event_time"] = pd.to_datetime(working["event_time"], errors="coerce")
    reference_date = working["event_time"].max()

    rfm = (
        working.groupby("user_id")
        .agg(
            recency_days=("event_time", lambda x: (reference_date - x.max()).days),
            frequency=("product_id", "count"),
            monetary_value=("price", "sum"),
            unique_products=("product_id", "nunique"),
        )
        .reset_index()
    )
    return rfm


def create_user_item_matrix(interactions: pd.DataFrame) -> pd.DataFrame:
    """Pivot interactions into a dense user-item matrix."""
    matrix = interactions.pivot_table(
        index="user_id",
        columns="product_id",
        values="quantity",
        aggfunc="sum",
        fill_value=0,
    )
    return matrix


def create_sparse_interaction_matrix(interactions: pd.DataFrame) -> tuple[csr_matrix, pd.Index, pd.Index]:
    """Convert interactions to a CSR sparse matrix."""
    matrix = create_user_item_matrix(interactions)
    sparse_matrix = csr_matrix(matrix.values)
    return sparse_matrix, matrix.index, matrix.columns


def run_pca(features: pd.DataFrame, variance_threshold: float = 0.95) -> tuple[PCA, np.ndarray, pd.DataFrame]:
    """Scale numeric features and fit PCA."""
    numeric_features = features.select_dtypes(include=["number"]).copy()
    if numeric_features.empty:
        raise ValueError("No numeric features available for PCA.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric_features)

    pca = PCA(n_components=variance_threshold, random_state=42)
    transformed = pca.fit_transform(scaled)

    explained = pd.DataFrame(
        {
            "component": range(1, len(pca.explained_variance_ratio_) + 1),
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
        }
    )
    return pca, transformed, explained


def save_feature_frame(df: pd.DataFrame, filename: str) -> Path:
    """Save feature-engineered data under data/processed."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DATA_DIR / filename
    df.to_csv(path, index=False)
    return path
