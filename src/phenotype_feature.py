# src/phenotype_feature.py

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
from sklearn.cluster import KMeans

from utils.helpers import get_data_paths
from src.preprocessing import (
    load_raw_data,
    clean_data,
    select_features,
    preprocess_features,
    TARGET_COL,
)


@dataclass(frozen=True)
class PhenotypeConfig:
    k: int = 3
    random_state: int = 42


def build_phenotype_dataset(
    pheno_cfg: PhenotypeConfig | None = None
) -> pd.DataFrame:
    """
    Build dataset with phenotype_id using KMeans(k=3).
    IMPORTANT: TARGET_COL is NOT used during clustering.
    """
    if pheno_cfg is None:
        pheno_cfg = PhenotypeConfig()

    _, raw_dir, _, _ = get_data_paths()
    raw_path = raw_dir / "heart.csv"

    # Load + clean
    df = load_raw_data(raw_path)
    df_clean = clean_data(df)

    # Feature selection
    X_df, y = select_features(df_clean)

    # Feature preprocessing (scaling + encoding)
    X, _ = preprocess_features(X_df)

    # KMeans clustering
    km = KMeans(
        n_clusters=pheno_cfg.k,
        random_state=pheno_cfg.random_state,
        n_init=10,
    )
    phenotype_id = km.fit_predict(X)

    # Attach phenotype
    out = df_clean.copy()
    out["phenotype_id"] = phenotype_id
    out[TARGET_COL] = y.values

    return out
