# src/visualization.py

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from utils.helpers import ensure_dir


def plot_pca_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: Path,
):
    ensure_dir(save_path.parent)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    plt.figure()
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels)
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_tsne_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: Path,
    random_state: int = 42,
):
    ensure_dir(save_path.parent)

    tsne = TSNE(n_components=2, random_state=random_state)
    X_tsne = tsne.fit_transform(X)

    plt.figure()
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels)
    plt.title(title)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
