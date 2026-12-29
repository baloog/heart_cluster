from pathlib import Path
from typing import Tuple

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from utils.helpers import get_data_paths, ensure_dir

# -----------------------------
# Feature configuration
# -----------------------------
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach"]
CATEGORICAL_FEATURES = ["cp", "fbs", "restecg"]
TARGET_COL = "target"


# -----------------------------
# Data loading and cleaning
# -----------------------------
def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the raw heart dataset from CSV."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning:
    - Drop rows with missing values (can be improved later)
    """
    df_clean = df.dropna().copy()
    return df_clean


# -----------------------------
# Feature selection
# -----------------------------
def select_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split dataset into X (features) and y (target).
    """
    missing_cols = [
        c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]
        if c not in df.columns
    ]
    if missing_cols:
        raise ValueError(f"Missing expected columns in dataset: {missing_cols}")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET_COL].copy()
    return X, y


# -----------------------------
# Preprocessing
# -----------------------------
def build_preprocessor() -> ColumnTransformer:
    """Scale numeric features and one-hot encode categorical features."""
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def preprocess_features(
    X: pd.DataFrame
) -> Tuple[np.ndarray, ColumnTransformer]:
    """
    Fit the preprocessor on X and transform it into a numeric matrix.
    """
    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)
    return X_transformed, preprocessor


# -----------------------------
# High-level pipeline
# -----------------------------
def run_preprocessing_pipeline() -> Tuple[np.ndarray, pd.Series, pd.DataFrame]:
    """
    Full preprocessing pipeline:
    - Load raw data
    - Clean data
    - Select features and target
    - Scale + encode features

    Returns:
        X_transformed: np.ndarray
        y: pd.Series
        df_clean: pd.DataFrame
    """
    _, raw_dir, processed_dir, _ = get_data_paths()
    ensure_dir(processed_dir)

    raw_path = raw_dir / "heart.csv"
    df = load_raw_data(raw_path)
    df_clean = clean_data(df)

    X, y = select_features(df_clean)
    X_transformed, _ = preprocess_features(X)

    # Save cleaned dataset for reference
    df_clean.to_csv(processed_dir / "heart_clean.csv", index=False)

    return X_transformed, y, df_clean
