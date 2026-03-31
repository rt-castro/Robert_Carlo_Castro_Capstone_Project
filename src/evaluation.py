"""Evaluation helpers for the eCommerce recommender capstone."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from feature_engineering import create_user_item_matrix


def rmse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute RMSE for flattened arrays."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute MAE for flattened arrays."""
    return float(mean_absolute_error(y_true, y_pred))


def precision_at_k(actual_items: list[list[int]], predicted_items: list[list[int]], k: int = 10) -> float:
    """Compute average precision@k for recommendation lists."""
    scores = []
    for actual, predicted in zip(actual_items, predicted_items):
        top_k = predicted[:k]
        if not top_k:
            scores.append(0.0)
            continue
        overlap = len(set(actual).intersection(top_k))
        scores.append(overlap / min(k, len(top_k)))
    return float(np.mean(scores)) if scores else 0.0


def recall_at_k(actual_items: list[list[int]], predicted_items: list[list[int]], k: int = 10) -> float:
    """Compute average recall@k for recommendation lists."""
    scores = []
    for actual, predicted in zip(actual_items, predicted_items):
        if not actual:
            continue
        top_k = predicted[:k]
        overlap = len(set(actual).intersection(top_k))
        scores.append(overlap / len(set(actual)))
    return float(np.mean(scores)) if scores else 0.0


def ndcg_at_k(actual_items: list[list[int]], predicted_items: list[list[int]], k: int = 10) -> float:
    """Compute a simple binary relevance NDCG@k."""
    scores = []
    for actual, predicted in zip(actual_items, predicted_items):
        if not actual:
            continue

        dcg = 0.0
        for rank, item in enumerate(predicted[:k], start=1):
            if item in actual:
                dcg += 1.0 / np.log2(rank + 1)

        ideal_hits = min(len(actual), k)
        idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        scores.append(dcg / idcg if idcg else 0.0)

    return float(np.mean(scores)) if scores else 0.0


def build_metrics_frame(metrics: dict[str, float]) -> pd.DataFrame:
    """Return a tidy metrics DataFrame."""
    return pd.DataFrame(
        [{"metric": metric_name, "value": metric_value} for metric_name, metric_value in metrics.items()]
    )


def leave_one_out_split(
    interactions: pd.DataFrame,
    min_interactions: int = 3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a per-user leave-one-out split from aggregated user-product interactions."""
    rng = np.random.default_rng(random_state)
    eligible_users = (
        interactions.groupby("user_id")["product_id"].nunique().loc[lambda values: values >= min_interactions].index
    )

    evaluation_rows = []
    for user_id in eligible_users:
        user_rows = interactions[interactions["user_id"] == user_id]
        chosen_position = int(rng.integers(0, len(user_rows)))
        evaluation_rows.append(user_rows.iloc[chosen_position].name)

    test_interactions = interactions.loc[evaluation_rows].copy()
    train_interactions = interactions.drop(index=evaluation_rows).copy()

    return train_interactions, test_interactions


def _align_matrix_to_catalog(
    train_matrix: pd.DataFrame,
    user_ids: list[int],
    product_ids: list[int],
) -> pd.DataFrame:
    """Align a user-item matrix to the full train/test evaluation catalog."""
    aligned = train_matrix.reindex(index=user_ids, columns=product_ids, fill_value=0)
    aligned.index = aligned.index.astype(int)
    aligned.columns = aligned.columns.astype(int)
    return aligned


def evaluate_collaborative_models(
    interactions: pd.DataFrame,
    product_catalog: pd.DataFrame | None = None,
    top_k: int = 10,
    min_interactions: int = 3,
    random_state: int = 42,
    sample_users: int = 20,
    candidate_pool_size: int = 300,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate collaborative and hybrid recommenders on held-out user interactions."""
    from model_training import (
        recommend_for_user,
        recommend_for_user_svd,
        recommend_for_user_user_based,
        score_content_based_candidate,
        score_item_based_candidate,
        score_svd_candidate,
        score_user_based_candidate,
        train_content_based_model,
        train_item_similarity_model,
        train_matrix_factorization_model,
        train_user_similarity_model,
    )

    train_interactions, test_interactions = leave_one_out_split(
        interactions,
        min_interactions=min_interactions,
        random_state=random_state,
    )

    evaluation_user_ids = sorted(test_interactions["user_id"].astype(int).unique().tolist())

    if sample_users and len(evaluation_user_ids) > sample_users:
        sampled_user_ids = sorted(
            test_interactions.groupby("user_id")["quantity"].sum().sort_values(ascending=False).head(sample_users).index.tolist()
        )
        test_interactions = test_interactions[test_interactions["user_id"].isin(sampled_user_ids)].copy()
        evaluation_user_ids = sampled_user_ids

    filtered_train_interactions = train_interactions[train_interactions["user_id"].isin(evaluation_user_ids)].copy()
    train_matrix = create_user_item_matrix(filtered_train_interactions)
    product_ids = sorted(interactions["product_id"].astype(int).unique().tolist())
    train_matrix = _align_matrix_to_catalog(train_matrix, evaluation_user_ids, product_ids)
    popular_candidates = (
        train_interactions.groupby("product_id")["quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(candidate_pool_size)
        .index.astype(int)
        .tolist()
    )

    user_similarity = train_user_similarity_model(train_matrix)
    item_similarity = train_item_similarity_model(train_matrix)
    content_similarity = None
    if product_catalog is not None:
        aligned_catalog = product_catalog.copy()
        aligned_catalog["product_id"] = aligned_catalog["product_id"].astype(int)
        aligned_catalog = aligned_catalog.drop_duplicates(subset=["product_id"]).reset_index(drop=True)
        content_similarity, _ = train_content_based_model(aligned_catalog)
    svd_model, user_factors = train_matrix_factorization_model(train_matrix, n_components=20)

    model_predictions: dict[str, list[list[int]]] = {
        "user_based_cf": [],
        "item_based_cf": [],
        "svd": [],
    }
    if content_similarity is not None:
        model_predictions["hybrid"] = []
    actual_items: list[list[int]] = []
    model_actual_scores: dict[str, list[float]] = {
        "user_based_cf": [],
        "item_based_cf": [],
        "svd": [],
    }
    if content_similarity is not None:
        model_actual_scores["hybrid"] = []
    model_predicted_scores: dict[str, list[float]] = {
        "user_based_cf": [],
        "item_based_cf": [],
        "svd": [],
    }
    if content_similarity is not None:
        model_predicted_scores["hybrid"] = []

    for _, row in test_interactions.iterrows():
        user_id = int(row["user_id"])
        product_id = int(row["product_id"])
        actual_quantity = float(row["quantity"])
        user_history = train_matrix.loc[user_id]
        rated_products = set(user_history[user_history > 0].index.astype(int).tolist())
        candidate_products = [candidate for candidate in popular_candidates if candidate not in rated_products]
        if product_id not in candidate_products:
            candidate_products.append(product_id)

        user_based_scored = [
            (
                candidate,
                score_user_based_candidate(user_id, candidate, train_matrix, user_similarity),
            )
            for candidate in candidate_products
        ]
        item_based_scored = [
            (
                candidate,
                score_item_based_candidate(user_id, candidate, train_matrix, item_similarity),
            )
            for candidate in candidate_products
        ]
        svd_scored = [
            (
                candidate,
                score_svd_candidate(user_id, candidate, train_matrix, svd_model, user_factors),
            )
            for candidate in candidate_products
        ]

        user_based_recs = [product for product, _ in sorted(user_based_scored, key=lambda item: item[1], reverse=True)[:top_k]]
        item_based_recs = [product for product, _ in sorted(item_based_scored, key=lambda item: item[1], reverse=True)[:top_k]]
        svd_recs = [product for product, _ in sorted(svd_scored, key=lambda item: item[1], reverse=True)[:top_k]]
        hybrid_scored = []
        hybrid_recs: list[int] = []
        if content_similarity is not None:
            hybrid_scored = [
                (
                    candidate,
                    0.7 * score_item_based_candidate(user_id, candidate, train_matrix, item_similarity)
                    + 0.3 * score_content_based_candidate(user_id, candidate, train_matrix, content_similarity),
                )
                for candidate in candidate_products
            ]
            hybrid_recs = [product for product, _ in sorted(hybrid_scored, key=lambda item: item[1], reverse=True)[:top_k]]

        actual_items.append([product_id])
        model_predictions["user_based_cf"].append(user_based_recs)
        model_predictions["item_based_cf"].append(item_based_recs)
        model_predictions["svd"].append(svd_recs)
        if content_similarity is not None:
            model_predictions["hybrid"].append(hybrid_recs)

        model_actual_scores["user_based_cf"].append(actual_quantity)
        model_actual_scores["item_based_cf"].append(actual_quantity)
        model_actual_scores["svd"].append(actual_quantity)
        if content_similarity is not None:
            model_actual_scores["hybrid"].append(actual_quantity)

        user_based_score_lookup = dict(user_based_scored)
        item_based_score_lookup = dict(item_based_scored)
        svd_score_lookup = dict(svd_scored)
        model_predicted_scores["user_based_cf"].append(float(user_based_score_lookup.get(product_id, 0.0)))
        model_predicted_scores["item_based_cf"].append(float(item_based_score_lookup.get(product_id, 0.0)))
        model_predicted_scores["svd"].append(float(svd_score_lookup.get(product_id, 0.0)))
        if content_similarity is not None:
            hybrid_score_lookup = dict(hybrid_scored)
            model_predicted_scores["hybrid"].append(float(hybrid_score_lookup.get(product_id, 0.0)))

    metric_rows = []
    for model_name, predicted_items in model_predictions.items():
        hits = [int(actual[0] in predicted[:top_k]) for actual, predicted in zip(actual_items, predicted_items)]
        unique_recommended_items = {
            item for recommendation_list in predicted_items for item in recommendation_list[:top_k]
        }
        metric_rows.extend(
            [
                {"model": model_name, "metric": "precision_at_k", "value": precision_at_k(actual_items, predicted_items, k=top_k)},
                {"model": model_name, "metric": "recall_at_k", "value": recall_at_k(actual_items, predicted_items, k=top_k)},
                {"model": model_name, "metric": "ndcg_at_k", "value": ndcg_at_k(actual_items, predicted_items, k=top_k)},
                {"model": model_name, "metric": "hit_rate_at_k", "value": float(np.mean(hits)) if hits else 0.0},
                {
                    "model": model_name,
                    "metric": "catalog_coverage_at_k",
                    "value": float(len(unique_recommended_items) / train_matrix.shape[1]) if train_matrix.shape[1] else 0.0,
                },
                {
                    "model": model_name,
                    "metric": "rmse_on_heldout_quantity",
                    "value": rmse_score(
                        np.array(model_actual_scores[model_name], dtype=float),
                        np.array(model_predicted_scores[model_name], dtype=float),
                    ),
                },
                {
                    "model": model_name,
                    "metric": "mae_on_heldout_quantity",
                    "value": mae_score(
                        np.array(model_actual_scores[model_name], dtype=float),
                        np.array(model_predicted_scores[model_name], dtype=float),
                    ),
                },
            ]
        )

    metrics_df = pd.DataFrame(metric_rows)
    artifacts = {
        "train_interactions": train_interactions,
        "test_interactions": test_interactions,
        "train_matrix": train_matrix,
        "user_similarity": user_similarity,
        "item_similarity": item_similarity,
        "content_similarity": content_similarity,
        "svd_model": svd_model,
        "user_factors": user_factors,
    }
    return metrics_df, artifacts
