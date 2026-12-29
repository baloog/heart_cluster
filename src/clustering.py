# src/clustering.py

from typing import Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture


def run_kmeans(X: np.ndarray, k: int, random_state: int = 42) -> np.ndarray:
    model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = model.fit_predict(X)
    return labels


def run_gmm(X: np.ndarray, k: int, random_state: int = 42) -> np.ndarray:
    model = GaussianMixture(n_components=k, random_state=random_state)
    labels = model.fit_predict(X)
    return labels


def run_agglomerative(
    X: np.ndarray, k: int, linkage: str = "ward"
) -> np.ndarray:
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    labels = model.fit_predict(X)
    return labels


def run_dbscan(
    X: np.ndarray, eps: float = 0.5, min_samples: int = 5
) -> np.ndarray:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    return labels


def run_all_algorithms(
    X: np.ndarray,
    ks: Tuple[int, ...] = (2, 3, 4, 5),
) -> Dict[Tuple[str, int], np.ndarray]:
    """
    Run KMeans, GMM, Agglomerative for each k.
    DBSCAN is run once (key: ('dbscan', -1)).
    Returns dict mapping (algorithm_name, k) to cluster labels.
    """
    solutions = {}

    for k in ks:
        solutions[("kmeans", k)] = run_kmeans(X, k)
        solutions[("gmm", k)] = run_gmm(X, k)
        solutions[("agglo", k)] = run_agglomerative(X, k)

    # DBSCAN (no k)
    solutions[("dbscan", -1)] = run_dbscan(X)

    return solutions
