"""Modeling helpers for the eCommerce recommender capstone."""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

from data_preprocessing import (
    build_interaction_frame,
    clean_ecommerce_data,
    ensure_directories,
    load_raw_data,
    save_processed_data,
)
from evaluation import build_metrics_frame, evaluate_collaborative_models
from feature_engineering import create_sparse_interaction_matrix, create_user_item_matrix


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def train_popularity_baseline(interactions: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Rank products by observed interaction quantity."""
    recommendations = (
        interactions.groupby("product_id", as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "popularity_score"})
        .sort_values("popularity_score", ascending=False)
        .head(top_n)
    )
    return recommendations


def build_product_catalog(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Create a product metadata table with category hierarchy and brand information."""
    catalog = (
        clean_df.sort_values("event_time")
        .groupby("product_id", as_index=False)
        .agg(
            category_code=("category_code", "last"),
            category_level_1=("category_level_1", "last"),
            category_level_2=("category_level_2", "last"),
            category_level_3=("category_level_3", "last"),
            brand=("brand", "last"),
            price=("price", "median"),
        )
    )
    catalog["category_code"] = catalog["category_code"].fillna("unknown_category")
    catalog["category_level_1"] = catalog["category_level_1"].fillna("unknown")
    catalog["category_level_2"] = catalog["category_level_2"].fillna("unknown")
    catalog["category_level_3"] = catalog["category_level_3"].fillna("unknown")
    catalog["brand"] = catalog["brand"].fillna("unknown_brand")
    catalog["content_text"] = (
        catalog["category_level_1"].astype(str)
        + " "
        + catalog["category_level_2"].astype(str)
        + " "
        + catalog["category_level_3"].astype(str)
        + " "
        + catalog["category_code"].astype(str)
        + " "
        + catalog["brand"].astype(str)
    )
    return catalog


def train_content_based_model(product_catalog: pd.DataFrame) -> tuple[pd.DataFrame, TfidfVectorizer]:
    """Compute product-product similarity from category and brand text."""
    vectorizer = TfidfVectorizer()
    product_features = vectorizer.fit_transform(product_catalog["content_text"])
    similarity = cosine_similarity(product_features)
    similarity_df = pd.DataFrame(
        similarity,
        index=product_catalog["product_id"],
        columns=product_catalog["product_id"],
    )
    return similarity_df, vectorizer


def train_item_similarity_model(user_item_matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute item-item cosine similarity from the user-item matrix."""
    similarity = cosine_similarity(user_item_matrix.T)
    return pd.DataFrame(
        similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns,
    )


def train_user_similarity_model(user_item_matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute user-user cosine similarity from the user-item matrix."""
    similarity = cosine_similarity(user_item_matrix)
    return pd.DataFrame(
        similarity,
        index=user_item_matrix.index,
        columns=user_item_matrix.index,
    )


def train_matrix_factorization_model(user_item_matrix: pd.DataFrame, n_components: int = 20) -> tuple[TruncatedSVD, np.ndarray]:
    """Fit a TruncatedSVD model on the user-item matrix."""
    effective_components = max(2, min(n_components, min(user_item_matrix.shape) - 1))
    svd_model = TruncatedSVD(n_components=effective_components, random_state=42)
    user_factors = svd_model.fit_transform(user_item_matrix)
    return svd_model, user_factors


def recommend_similar_products(
    product_id: int,
    similarity_matrix: pd.DataFrame,
    interactions: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return similar products for a given product."""
    if product_id not in similarity_matrix.index:
        raise KeyError(f"Product {product_id} not found in the similarity matrix.")

    recommendations = (
        similarity_matrix.loc[product_id]
        .drop(product_id)
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )
    recommendations.columns = ["product_id", "similarity_score"]

    popularity = interactions.groupby("product_id", as_index=False)["quantity"].sum()
    popularity = popularity.rename(columns={"quantity": "interaction_volume"})
    recommendations = recommendations.merge(popularity, on="product_id", how="left")
    return recommendations


def recommend_content_based_products(
    product_id: int,
    content_similarity_matrix: pd.DataFrame,
    product_catalog: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Recommend similar products using metadata similarity."""
    if product_id not in content_similarity_matrix.index:
        raise KeyError(f"Product {product_id} not found in the content similarity matrix.")

    recommendations = (
        content_similarity_matrix.loc[product_id]
        .drop(product_id)
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )
    recommendations.columns = ["product_id", "content_similarity_score"]
    recommendations = recommendations.merge(
        product_catalog[
            [
                "product_id",
                "category_code",
                "category_level_1",
                "category_level_2",
                "category_level_3",
                "brand",
                "price",
            ]
        ],
        on="product_id",
        how="left",
    )
    return recommendations


def score_content_based_candidate(
    user_id: int,
    product_id: int,
    user_item_matrix: pd.DataFrame,
    content_similarity_matrix: pd.DataFrame,
) -> float:
    """Score a candidate item for a user using taxonomy and brand similarity."""
    if user_id not in user_item_matrix.index:
        raise KeyError(f"User {user_id} not found in the user-item matrix.")
    if product_id not in content_similarity_matrix.index:
        return 0.0

    user_vector = user_item_matrix.loc[user_id]
    rated_products = user_vector[user_vector > 0].index.tolist()
    if not rated_products:
        return 0.0

    rated_products = [rated_product for rated_product in rated_products if rated_product in content_similarity_matrix.columns]
    if not rated_products:
        return 0.0

    content_scores = content_similarity_matrix.loc[product_id, rated_products]
    interaction_weights = user_vector.loc[rated_products]
    denominator = interaction_weights.abs().sum()
    return float((content_scores * interaction_weights).sum() / denominator) if denominator else 0.0


def recommend_for_user(
    user_id: int,
    user_item_matrix: pd.DataFrame,
    similarity_matrix: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Generate item-based recommendations for a user."""
    if user_id not in user_item_matrix.index:
        raise KeyError(f"User {user_id} not found in the user-item matrix.")

    user_vector = user_item_matrix.loc[user_id]
    rated_products = user_vector[user_vector > 0].index.tolist()
    unrated_products = user_vector[user_vector == 0].index.tolist()

    scores = []
    for candidate in unrated_products:
        score = score_item_based_candidate(user_id, candidate, user_item_matrix, similarity_matrix)
        scores.append((candidate, score))

    recommendations = pd.DataFrame(scores, columns=["product_id", "predicted_score"])
    return recommendations.sort_values("predicted_score", ascending=False).head(top_n)


def score_item_based_candidate(
    user_id: int,
    product_id: int,
    user_item_matrix: pd.DataFrame,
    similarity_matrix: pd.DataFrame,
) -> float:
    """Score a candidate item for a user using item-item collaborative filtering."""
    if user_id not in user_item_matrix.index:
        raise KeyError(f"User {user_id} not found in the user-item matrix.")
    if product_id not in similarity_matrix.index:
        return 0.0

    user_vector = user_item_matrix.loc[user_id]
    rated_products = user_vector[user_vector > 0].index.tolist()
    if not rated_products:
        return 0.0

    similar_items = similarity_matrix.loc[product_id, rated_products]
    ratings = user_vector.loc[rated_products]
    denominator = similar_items.abs().sum()
    return float((similar_items * ratings).sum() / denominator) if denominator else 0.0


def recommend_for_user_user_based(
    user_id: int,
    user_item_matrix: pd.DataFrame,
    user_similarity_matrix: pd.DataFrame,
    top_n: int = 10,
    n_neighbors: int = 20,
) -> pd.DataFrame:
    """Generate user-based collaborative filtering recommendations."""
    if user_id not in user_item_matrix.index:
        raise KeyError(f"User {user_id} not found in the user-item matrix.")

    similar_users = (
        user_similarity_matrix.loc[user_id]
        .drop(user_id, errors="ignore")
        .sort_values(ascending=False)
        .head(n_neighbors)
    )

    user_vector = user_item_matrix.loc[user_id]
    unrated_products = user_vector[user_vector == 0].index.tolist()

    scores = []
    for candidate in unrated_products:
        score = score_user_based_candidate(
            user_id,
            candidate,
            user_item_matrix,
            user_similarity_matrix,
            n_neighbors=n_neighbors,
        )
        scores.append((candidate, score))

    recommendations = pd.DataFrame(scores, columns=["product_id", "predicted_score"])
    return recommendations.sort_values("predicted_score", ascending=False).head(top_n)


def score_user_based_candidate(
    user_id: int,
    product_id: int,
    user_item_matrix: pd.DataFrame,
    user_similarity_matrix: pd.DataFrame,
    n_neighbors: int = 20,
) -> float:
    """Score a candidate item for a user using user-user collaborative filtering."""
    if user_id not in user_item_matrix.index:
        raise KeyError(f"User {user_id} not found in the user-item matrix.")
    if product_id not in user_item_matrix.columns:
        return 0.0

    similar_users = (
        user_similarity_matrix.loc[user_id]
        .drop(user_id, errors="ignore")
        .sort_values(ascending=False)
        .head(n_neighbors)
    )
    if similar_users.empty:
        return 0.0

    neighbor_ratings = user_item_matrix.loc[similar_users.index, product_id]
    weighted_sum = float((neighbor_ratings * similar_users).sum())
    denominator = float(similar_users[neighbor_ratings > 0].abs().sum())
    return weighted_sum / denominator if denominator else 0.0


def recommend_for_user_svd(
    user_id: int,
    user_item_matrix: pd.DataFrame,
    svd_model: TruncatedSVD,
    user_factors: np.ndarray,
    top_n: int = 10,
) -> pd.DataFrame:
    """Generate recommendations from the reconstructed SVD interaction space."""
    if user_id not in user_item_matrix.index:
        raise KeyError(f"User {user_id} not found in the user-item matrix.")

    score_series = score_svd_candidates(user_id, user_item_matrix, svd_model, user_factors)

    rated_products = user_item_matrix.loc[user_id]
    unrated_scores = score_series[rated_products == 0]

    recommendations = (
        unrated_scores.sort_values(ascending=False).head(top_n).reset_index().rename(columns={"index": "product_id"})
    )
    return recommendations


def score_svd_candidates(
    user_id: int,
    user_item_matrix: pd.DataFrame,
    svd_model: TruncatedSVD,
    user_factors: np.ndarray,
) -> pd.Series:
    """Return SVD scores for every catalog item for one user."""
    if user_id not in user_item_matrix.index:
        raise KeyError(f"User {user_id} not found in the user-item matrix.")

    user_position = user_item_matrix.index.get_loc(user_id)
    reconstructed_scores = np.dot(user_factors[user_position], svd_model.components_)
    return pd.Series(reconstructed_scores, index=user_item_matrix.columns, name="predicted_score")


def score_svd_candidate(
    user_id: int,
    product_id: int,
    user_item_matrix: pd.DataFrame,
    svd_model: TruncatedSVD,
    user_factors: np.ndarray,
) -> float:
    """Score a single candidate item for a user using TruncatedSVD."""
    if product_id not in user_item_matrix.columns:
        return 0.0
    score_series = score_svd_candidates(user_id, user_item_matrix, svd_model, user_factors)
    return float(score_series.loc[product_id])


def build_hybrid_recommendations(
    user_recommendations: pd.DataFrame,
    content_recommendations: pd.DataFrame,
    popularity_recommendations: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Combine recommendation sources into a simple weighted hybrid ranking."""
    hybrid = user_recommendations.copy()
    hybrid = hybrid.rename(columns={"predicted_score": "collaborative_score"})
    hybrid = hybrid.merge(
        content_recommendations[["product_id", "content_similarity_score"]],
        on="product_id",
        how="outer",
    )
    hybrid = hybrid.merge(
        popularity_recommendations[["product_id", "popularity_score"]],
        on="product_id",
        how="outer",
    )
    hybrid = hybrid.fillna(0)
    hybrid["hybrid_score"] = (
        0.5 * hybrid["collaborative_score"]
        + 0.3 * hybrid["content_similarity_score"]
        + 0.2 * hybrid["popularity_score"]
    )
    return hybrid.sort_values("hybrid_score", ascending=False).head(top_n)


def recommend_hybrid_for_user(
    user_id: int,
    user_item_matrix: pd.DataFrame,
    item_similarity_matrix: pd.DataFrame,
    content_similarity_matrix: pd.DataFrame,
    top_n: int = 10,
    collaborative_weight: float = 0.7,
    content_weight: float = 0.3,
) -> pd.DataFrame:
    """Generate hybrid recommendations by blending item CF with content similarity."""
    if user_id not in user_item_matrix.index:
        raise KeyError(f"User {user_id} not found in the user-item matrix.")

    user_vector = user_item_matrix.loc[user_id]
    unrated_products = user_vector[user_vector == 0].index.tolist()

    scores = []
    for candidate in unrated_products:
        collaborative_score = score_item_based_candidate(user_id, candidate, user_item_matrix, item_similarity_matrix)
        content_score = score_content_based_candidate(user_id, candidate, user_item_matrix, content_similarity_matrix)
        hybrid_score = collaborative_weight * collaborative_score + content_weight * content_score
        scores.append((candidate, collaborative_score, content_score, hybrid_score))

    recommendations = pd.DataFrame(
        scores,
        columns=["product_id", "collaborative_score", "content_similarity_score", "hybrid_score"],
    )
    return recommendations.sort_values("hybrid_score", ascending=False).head(top_n)


def evaluate_models(
    interactions: pd.DataFrame,
    user_item_matrix: pd.DataFrame,
    product_catalog: pd.DataFrame | None = None,
    sample_users: int = 20,
) -> pd.DataFrame:
    """Evaluate collaborative and hybrid recommenders on held-out user interactions."""
    collaborative_metrics, artifacts = evaluate_collaborative_models(
        interactions,
        product_catalog=product_catalog,
        top_k=10,
        sample_users=sample_users,
    )

    summary_metrics = {
        "n_users": float(user_item_matrix.shape[0]),
        "n_products": float(user_item_matrix.shape[1]),
        "evaluation_train_rows": float(len(artifacts["train_interactions"])),
        "evaluation_test_rows": float(len(artifacts["test_interactions"])),
    }
    summary_df = build_metrics_frame(summary_metrics)
    summary_df.insert(0, "model", "dataset")

    return pd.concat([collaborative_metrics, summary_df], ignore_index=True)


def save_pickle_artifact(obj: object, filename: str) -> Path:
    """Serialize an object under models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = MODELS_DIR / filename
    with open(artifact_path, "wb") as file_handle:
        pickle.dump(obj, file_handle)
    return artifact_path


def main(sample_rows: int | None = 250000) -> None:
    """Run the end-to-end recommender preparation pipeline."""
    ensure_directories()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting eCommerce recommender system pipeline")
    raw_df = load_raw_data(nrows=sample_rows)
    clean_df = clean_ecommerce_data(raw_df)
    interactions = build_interaction_frame(clean_df)
    product_catalog = build_product_catalog(clean_df)

    save_processed_data(clean_df, "cleaned_ecommerce_events.csv")
    save_processed_data(interactions, "user_product_interactions.csv")
    save_processed_data(product_catalog, "product_catalog.csv")

    user_item_matrix = create_user_item_matrix(interactions)
    sparse_matrix, user_index, product_index = create_sparse_interaction_matrix(interactions)
    user_similarity_matrix = train_user_similarity_model(user_item_matrix)
    similarity_matrix = train_item_similarity_model(user_item_matrix)
    content_similarity_matrix, content_vectorizer = train_content_based_model(product_catalog)
    svd_model, user_factors = train_matrix_factorization_model(user_item_matrix)
    metrics_frame = evaluate_models(interactions, user_item_matrix, product_catalog=product_catalog)

    user_item_matrix.to_csv(PROCESSED_DIR / "user_item_matrix.csv")
    user_similarity_matrix.to_csv(PROCESSED_DIR / "user_similarity_matrix.csv")
    similarity_matrix.to_csv(PROCESSED_DIR / "item_similarity_matrix.csv")
    content_similarity_matrix.to_csv(PROCESSED_DIR / "content_similarity_matrix.csv")
    metrics_frame.to_csv(PROCESSED_DIR / "model_metrics.csv", index=False)

    save_pickle_artifact(sparse_matrix, "interaction_sparse.pkl")
    save_pickle_artifact(list(user_index), "user_index_to_id.pkl")
    save_pickle_artifact(list(product_index), "product_index_to_id.pkl")
    save_pickle_artifact(user_similarity_matrix, "user_similarity_matrix.pkl")
    save_pickle_artifact(similarity_matrix, "item_similarity_matrix.pkl")
    save_pickle_artifact(content_similarity_matrix, "content_similarity_matrix.pkl")
    save_pickle_artifact(content_vectorizer, "content_vectorizer.pkl")
    save_pickle_artifact(svd_model, "best_model.pkl")
    save_pickle_artifact(user_factors, "user_factors.pkl")

    print(f"Clean rows: {len(clean_df):,}")
    print(f"Interactions: {len(interactions):,}")
    print(f"User-item matrix shape: {user_item_matrix.shape}")
    print(f"Sparse matrix nnz: {sparse_matrix.nnz:,}")
    print("Artifacts saved to data/processed/ and models/")


if __name__ == "__main__":
    main()
