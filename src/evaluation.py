# src/evaluation.py

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


def compute_internal_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    """Compute internal clustering metrics. Handle edge cases (1 cluster, all noise)."""
    unique_labels = np.unique(labels)

    # If all points in one cluster or DBSCAN noise-only
    if len(unique_labels) < 2 or (len(unique_labels) == 1 and unique_labels[0] == -1):
        return {
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
        }

    metrics = {
        "silhouette": silhouette_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(X, labels),
    }
    return metrics


def compute_disease_stats_per_cluster(
    df: pd.DataFrame,
    labels: np.ndarray,
    target_col: str = "target",
) -> pd.DataFrame:
    """
    Join cluster labels to the original DataFrame and compute clinical stats.
    """
    df_with_cluster = df.copy()
    df_with_cluster["cluster"] = labels

    rows = []
    for cluster_id, group in df_with_cluster.groupby("cluster"):
        size = len(group)
        pct_disease = group[target_col].mean() * 100.0  # assuming 0/1
        row = {
            "cluster": cluster_id,
            "size": size,
            "pct_disease": pct_disease,
            "mean_age": group["age"].mean(),
            "mean_chol": group["chol"].mean(),
            "mean_trestbps": group["trestbps"].mean(),
            "mean_thalach": group["thalach"].mean(),
        }
        rows.append(row)

    stats_df = pd.DataFrame(rows)
    return stats_df


def evaluate_all_solutions(
    X: np.ndarray,
    df: pd.DataFrame,
    solutions: Dict[Tuple[str, int], np.ndarray],
    target_col: str = "target",
) -> pd.DataFrame:
    """
    For each clustering solution, compute internal metrics and basic clinical stats.
    Returns a summary DataFrame with one row per solution.
    """
    records = []

    for (algo, k), labels in solutions.items():
        metrics = compute_internal_metrics(X, labels)
        stats_df = compute_disease_stats_per_cluster(df, labels, target_col=target_col)

        # Example aggregate clinical metric: range of pct_disease across clusters
        pct_range = stats_df["pct_disease"].max() - stats_df["pct_disease"].min()

        record = {
            "algorithm": algo,
            "k": k,
            "silhouette": metrics["silhouette"],
            "davies_bouldin": metrics["davies_bouldin"],
            "calinski_harabasz": metrics["calinski_harabasz"],
            "pct_disease_range": pct_range,
            "n_clusters": stats_df["cluster"].nunique(),
        }
        records.append(record)

    summary_df = pd.DataFrame(records)
    return summary_df
