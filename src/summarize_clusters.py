# src/summarize_clusters.py

from typing import List, Dict

import pandas as pd
import numpy as np


def format_cluster_summary(
    cluster_id: int,
    cluster_df: pd.DataFrame,
    target_col: str = "target",
) -> str:
    n = len(cluster_df)
    mean_age = cluster_df["age"].mean()
    mean_chol = cluster_df["chol"].mean()
    mean_bp = cluster_df["trestbps"].mean()
    mean_thalach = cluster_df["thalach"].mean()
    pct_disease = cluster_df[target_col].mean() * 100.0

    # simple chest pain + ECG information
    cp_counts = cluster_df["cp"].value_counts(normalize=True) * 100
    dominant_cp = cp_counts.idxmax()
    dominant_cp_pct = cp_counts.max()

    restecg_counts = cluster_df["restecg"].value_counts(normalize=True) * 100
    dominant_ecg = restecg_counts.idxmax()
    dominant_ecg_pct = restecg_counts.max()

    summary = (
        f"Cluster {cluster_id} contains {n} patients with a mean age of "
        f"{mean_age:.1f} years. The mean cholesterol level is {mean_chol:.1f} mg/dL, "
        f"and the mean resting blood pressure is {mean_bp:.1f} mmHg. "
        f"The average maximum heart rate achieved is {mean_thalach:.1f} bpm. "
        f"Approximately {pct_disease:.1f}% of patients in this cluster have "
        f"clinically confirmed heart disease. The most common chest pain type is "
        f"{dominant_cp} (about {dominant_cp_pct:.1f}% of patients), and the most "
        f"frequent resting ECG category is {dominant_ecg} "
        f"(about {dominant_ecg_pct:.1f}% of patients)."
    )
    return summary


def summarize_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    target_col: str = "target",
) -> List[Dict]:
    df_local = df.copy()
    df_local["cluster"] = labels

    summaries: List[Dict] = []

    for cluster_id, group in df_local.groupby("cluster"):
        summary_text = format_cluster_summary(cluster_id, group, target_col=target_col)
        summaries.append(
            {
                "cluster": cluster_id,
                "summary": summary_text,
                "n_patients": len(group),
            }
        )

    return summaries
